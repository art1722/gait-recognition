"""Registry storage: interrupted commits, concurrent registration, physical cleanup and model output checks.
All data are synthetic. Only a child process exits abruptly. No live registry is accessed.
"""

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from gaitrec.api.app import create_app
from gaitrec.api.registry import Registry
from gaitrec.api.service import GaitService
from gaitrec.api.settings import REPO_ROOT, load_settings


def add(reg, name):
    reg.add(name, [("test", np.ones((8, 17, 3)))], {"m1": [np.ones(2)], "m2": [np.ones(2)]})


def stored_keys(root):
    keys = set()
    for path in (root / "embeddings").glob("*.npz"):
        with np.load(path, allow_pickle=False) as data:
            keys.update(data["keys"].tolist())
    return keys


@pytest.mark.parametrize("moment", ["before", "after"])
def test_process_exit_at_commit(tmp_path, moment):
    add(Registry(tmp_path), "075")
    code = """
import os, sys
from test_registry_storage import Registry, add
reg=Registry(sys.argv[1])
save=reg._save_index
def interrupt(persons):
    if sys.argv[2]=='after':
        save(persons)
    os._exit(37)
reg._save_index=interrupt
add(reg,'076')
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), moment], cwd=Path(__file__).resolve().parent, timeout=40
    )
    assert result.returncode == 37
    again = Registry(tmp_path)
    assert set(again.persons) == ({"075", "076"} if moment == "after" else {"075"})
    for model in ("m1", "m2"):
        assert set(again.vectors(model)) == set(again.clip_keys())
    for key in again.clip_keys():
        assert again.skeleton(key).shape == (8, 17, 3)


def test_duplicate_threads(tmp_path):
    reg = Registry(tmp_path)
    barrier = threading.Barrier(8)

    def register(_):
        barrier.wait(10)
        try:
            add(reg, "075")
            return 1
        except FileExistsError:
            return 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(register, range(8))) == 1
    assert len(Registry(tmp_path).clip_keys()) == 1
    assert len(list(tmp_path.rglob("*.npy"))) == 1


def test_delete_cleans_previous_model_cache(tmp_path):
    add(Registry(tmp_path), "075")
    reg = Registry(tmp_path)
    key = reg.clip_keys()[0]
    reg.store_vectors("changed_settings", {key: np.zeros(2)})
    reg.delete("075")
    assert not Registry(tmp_path).persons
    assert key not in stored_keys(tmp_path), "Inactive model caches still contain the deleted embedding"


def test_partial_write_cleans_staged_vectors(tmp_path):
    reg = Registry(tmp_path)
    add(reg, "075")
    save = reg._save_vectors

    def fail_second(model, values):
        if model == "m2":
            raise OSError("simulated write failure")
        save(model, values)

    with patch.object(reg, "_save_vectors", side_effect=fail_second), pytest.raises(OSError):
        add(reg, "076")
    again = Registry(tmp_path)
    assert set(again.persons) == {"075"}
    assert set(again.vectors("m1")) == set(again.clip_keys())
    assert stored_keys(tmp_path) == set(again.clip_keys()), "Orphaned staged embedding remains on disk"


def test_interruption_just_after_index_replace(tmp_path):
    reg = Registry(tmp_path)
    save = reg._save_index

    def interrupt(persons):
        save(persons)
        raise KeyboardInterrupt("simulated after successful index replacement")

    with patch.object(reg, "_save_index", side_effect=interrupt), pytest.raises(KeyboardInterrupt):
        add(reg, "075")
    again = Registry(tmp_path)
    for key in again.clip_keys():
        assert again.skeleton(key).shape == (8, 17, 3)


class Worker:
    def __init__(self, spec, device, threads):
        self.spec = spec

    def wait_ready(self):
        return dict(approach=self.spec.approach, embedding_dim=2, checkpoint_sha256="test")

    def embed(self, clips):
        return np.ones((len(clips), 2))

    def close(self):
        pass


@pytest.fixture
def svc(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    config = yaml.safe_load((REPO_ROOT / "configs/api/local.yaml").read_text())
    config.update(data_root=str(data), registry_dir=str(tmp_path / "registry"), device="cpu")
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(config))
    service = GaitService(load_settings(path), worker_factory=Worker)
    service.start(wait=True)
    assert service.health()["status"] == "ready"
    yield service
    service.close()


def test_bad_json_object(svc):
    (svc.settings.data_root / "wrong.json").write_text('{"frames":[]}')
    with TestClient(create_app(svc, start=False), raise_server_exceptions=False) as client:
        assert client.get("/api/v1/files/wrong.json").status_code == 422


def test_reembedding_cannot_restore_deleted_vectors(svc):
    svc.register("075", skeletons=[np.ones((8, 17, 3))])
    key = svc.registry.clip_keys()[0]

    class ChangedWorker(Worker):
        def wait_ready(self):
            return dict(super().wait_ready(), checkpoint_sha256="new")

        def embed(self, clips):
            if self.spec.approach == "gaitgraph1":
                restarted.delete_person("075")
            return super().embed(clips)

    svc.close()
    restarted = GaitService(svc.settings, worker_factory=ChangedWorker)
    try:
        restarted.start(wait=True)
        assert restarted.health()["status"] == "ready"
        assert not restarted.persons()
        assert key not in stored_keys(restarted.registry.root)
    finally:
        restarted.close()


def test_query_never_silently_loses_a_person(svc):
    svc.register("075", skeletons=[np.ones((8, 17, 3))])
    with patch.object(svc.states["gaitgraph2"].worker, "embed", return_value=np.empty((0, 2))):
        try:
            svc.register("076", skeletons=[np.ones((8, 17, 3))])
        except (ValueError, RuntimeError):
            pass
    expected = {p["person_id"] for p in svc.persons()}
    for model in svc.states:
        result = svc.query(model, skeleton=np.ones((8, 17, 3)))
        assert {m["person_id"] for m in result["matches"]} == expected
