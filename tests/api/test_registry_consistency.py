"""Registry consistency under storage failures, file policy and a ten-person HTTP scenario, with synthetic workers."""

from unittest.mock import patch

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from gaitrec.api.app import create_app
from gaitrec.api.service import GaitService
from gaitrec.api.settings import REPO_ROOT, load_settings


class Worker:
    def __init__(self, spec, device, threads):
        self.spec = spec

    def wait_ready(self):
        return dict(approach=self.spec.approach, embedding_dim=2, checkpoint_sha256="demo", precision="fp32")

    def embed(self, clips):
        return np.array([[c[:, :, 0].mean(), c[:, :, 1].mean()] for c in clips], dtype=np.float32)

    def close(self):
        pass


@pytest.fixture
def service(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    cfg = yaml.safe_load((REPO_ROOT / "configs/api/local.yaml").read_text())
    cfg.update(data_root=str(source), registry_dir=str(tmp_path / "registry"), device="cpu")
    path = tmp_path / "review.yaml"
    path.write_text(yaml.safe_dump(cfg))
    s = GaitService(load_settings(path), worker_factory=Worker)
    s.start(wait=True)
    assert s.health()["status"] == "ready"
    yield s
    s.close()


def pose(subject, angle=90):
    return np.broadcast_to(np.array([int(subject), angle / 180, 1], dtype=np.float32), (8, 17, 3)).copy()


def test_http_ten_people(service):
    ids = [f"{i:03}" for i in range(75, 85)]
    with TestClient(create_app(service, start=False)) as client:
        for person in ids:
            name = f"{person}-nm01-090.npy"
            np.save(service.settings.data_root / name, pose(person))
            response = client.post("/api/v1/registry/persons", json={"person_id": person, "files": [name]})
            assert response.status_code == 201
        for model in service.states:
            for person in ids:
                for sequence in [5, 6]:
                    for angle in range(0, 181, 18):
                        probe = pose(person, angle)
                        probe[:, :, 0] += sequence / 1000
                        body = {"model": model, "skeleton": probe.tolist(), "top_k": 10}
                        response = client.post("/api/v1/query", json=body)
                        assert response.status_code == 200
                        result = response.json()
                        assert result["predicted_person"] == person
                        assert {match["person_id"] for match in result["matches"]} == set(ids)
                        assert result["registered_clips"] == 10


def test_second_worker_fails(service):
    with patch.object(service.states["gaitgraph2"].worker, "embed", side_effect=RuntimeError("model failed")):
        with pytest.raises(RuntimeError):
            service.register("075", skeletons=[pose(75)])
    assert not service.persons()
    assert not list(service.registry.root.rglob("*.npy"))


@pytest.mark.parametrize("operation", ["_save_index", "_save_vectors"])
def test_failed_registration_leaves_consistent_state(service, operation):
    service.register("075", skeletons=[pose(75)])
    with patch.object(service.registry, operation, side_effect=OSError("simulated storage failure")):
        with TestClient(create_app(service, start=False), raise_server_exceptions=False) as client:
            response = client.post(
                "/api/v1/registry/persons", json={"person_id": "076", "skeletons": [pose(76).tolist()]}
            )
            expected = ["075", "076"] if response.status_code == 201 else ["075"]
            observed = {"list": [p["person_id"] for p in service.persons()]}
            for model in service.states:
                result = service.query(model, skeleton=pose(76))
                observed[model] = sorted(m["person_id"] for m in result["matches"])
    again = GaitService(service.settings, worker_factory=Worker)
    again.start(wait=True)
    observed["restart"] = [p["person_id"] for p in again.persons()]
    again.close()
    assert all(v == expected for v in observed.values()), (response.status_code, expected, observed)


def test_failed_delete_does_not_change_live_index(service):
    service.register("075", skeletons=[pose(75)])
    with patch.object(service.registry, "_save_index", side_effect=OSError("simulated storage failure")):
        with pytest.raises(OSError):
            service.delete_person("075")
    assert [p["person_id"] for p in service.persons()] == ["075"]


def test_listing_matches_path_policy(service, tmp_path):
    outside = tmp_path / "outside.npy"
    np.save(outside, pose(75))
    try:
        (service.settings.data_root / "alias.npy").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this host: {exc}")
    with pytest.raises(KeyError):
        service.load_file("alias.npy")
    assert "alias.npy" not in service.files()["files"]


def test_empty_npy_returns_validation_error(service):
    (service.settings.data_root / "empty.npy").touch()
    with TestClient(create_app(service, start=False), raise_server_exceptions=False) as client:
        assert client.get("/api/v1/files/empty.npy").status_code == 422
