"""API service and endpoints with an in-process fake model on a small synthetic CASIA-B-style folder."""

import dataclasses
import json
import os
import pickle
import threading
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from gaitrec.api.app import create_app
from gaitrec.api.registry import Registry
from gaitrec.api.service import EmptyRegistryError, GaitService, NotReadyError
from gaitrec.api.settings import REPO_ROOT, load_settings

VIEWS = ["000", "090", "180"]
SEQUENCES = ["nm-01", "nm-05"]
SUBJECTS = ["075", "076", "077", "078"]


def write_folder(root):
    rng = np.random.default_rng(0)
    for subject in SUBJECTS:
        for sequence in SEQUENCES:
            for view in VIEWS:
                frames = 40 + int(rng.integers(0, 30))
                skeleton = np.zeros((frames, 17, 3), dtype=np.float32)
                skeleton[:, :, 0] = int(subject) + rng.normal(0, 0.05, (frames, 17))
                skeleton[:, :, 1] = int(view) / 180 + rng.normal(0, 0.01, (frames, 17))
                skeleton[:, :, 2] = 0.9
                path = root / subject / sequence / view / f"{view}.pkl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as stream:
                    pickle.dump(skeleton, stream)
    np.save(root / "visitor.npy", np.full((30, 17, 3), 0.5, dtype=np.float32))
    (root / "notes.txt").write_text("not a skeleton")


class FakeWorker:
    calls = 0
    sha = "fake"
    tta = True

    def __init__(self, spec, device, threads):
        self.spec = spec

    def wait_ready(self):
        return {
            "approach": self.spec.approach,
            "embedding_dim": 2,
            "test_time_augmentation": FakeWorker.tta,
            "checkpoint_sha256": FakeWorker.sha,
            "device": "cpu",
        }

    def embed(self, skeletons):
        FakeWorker.calls += len(skeletons)
        return np.stack([[s[:, :, 0].mean(), 0.01 * s[:, :, 1].mean()] for s in skeletons]).astype(np.float32)

    def close(self):
        pass


@pytest.fixture
def settings_file(tmp_path):
    write_folder(tmp_path / "data")
    values = {
        "data_root": str(tmp_path / "data"),
        "registry_dir": str(tmp_path / "registry"),
        "device": "cpu",
        "max_frames": 500,
        "models": {
            "gaitgraph1": {
                "approach": "gaitgraph1",
                "checkpoint": "x.pth",
                "config": "configs/gaitgraph1/smoke.yaml",
                "split": "final",
            },
            "gaitgraph2": {"approach": "gaitgraph2", "checkpoint": "x.pt", "assets_dir": "external/gaitgraph2_v0.1"},
        },
    }
    path = tmp_path / "api.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


def started(settings_file):
    service = GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    service.start(wait=True)
    return service


class BrokenWorker(FakeWorker):
    def wait_ready(self):
        if self.spec.approach == "gaitgraph2":
            raise RuntimeError("cannot load checkpoint")
        return super().wait_ready()


def with_values(tmp_path, settings_file, **changes):
    values = yaml.safe_load(settings_file.read_text())
    values.update(changes)
    path = tmp_path / f"changed_{len(list(tmp_path.glob('changed_*.yaml')))}.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


@pytest.fixture
def service(settings_file):
    FakeWorker.sha = "fake"
    FakeWorker.tta = True
    service = started(settings_file)
    yield service
    service.close()


def register_four(service):
    for subject in SUBJECTS:
        service.register(subject, files=[f"{subject}/nm-01/090/090.pkl"])


def test_committed_settings_load():
    settings = load_settings(REPO_ROOT / "configs/api/local.yaml")
    assert set(settings.models) == {"gaitgraph1", "gaitgraph2"}
    assert settings.models["gaitgraph1"].config == REPO_ROOT / "configs/gaitgraph1/final/gg1_final_300_100_b32.yaml"
    assert settings.data_root == (REPO_ROOT / "../data/CASIA-B_HRNet").resolve()
    assert settings.registry_dir == REPO_ROOT / "registry"


def test_docker_settings_match_local_except_container_paths():
    local = yaml.safe_load((REPO_ROOT / "configs/api/local.yaml").read_text())
    docker = yaml.safe_load((REPO_ROOT / "configs/api/docker.yaml").read_text())
    assert docker.pop("data_root") == "/data/CASIA-B_HRNet" and docker.pop("device") == "cpu"
    local.pop("data_root"), local.pop("device")
    assert docker == local
    assert load_settings(REPO_ROOT / "configs/api/docker.yaml").data_root.as_posix().endswith("/data/CASIA-B_HRNet")


def test_settings_reject_unknown_keys(tmp_path, settings_file):
    values = yaml.safe_load(settings_file.read_text())
    values["cache_dir"] = "results/api_cache"
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="cache_dir"):
        load_settings(bad)


def test_startup_is_ready_with_empty_registry(service):
    health = service.health()
    assert health["status"] == "ready"
    assert {m: v["status"] for m, v in health["models"].items()} == {"gaitgraph1": "ready", "gaitgraph2": "ready"}
    assert health["registry"] == {"persons": 0, "clips": 0}
    with pytest.raises(EmptyRegistryError):
        service.query("gaitgraph1", file="075/nm-05/000/000.pkl")


def test_files_lists_only_skeletons_and_filters_by_prefix(service):
    listing = service.files()
    assert listing["total"] == len(SUBJECTS) * len(SEQUENCES) * len(VIEWS) + 1
    assert "notes.txt" not in listing["files"] and "visitor.npy" in listing["files"]
    assert service.files(prefix="076/nm-05/")["files"] == [f"076/nm-05/{v}/{v}.pkl" for v in VIEWS]
    first, second = service.files(limit=2), service.files(offset=2, limit=2)
    assert len(first["files"]) == len(second["files"]) == 2 and second["offset"] == 2
    assert first["files"] + second["files"] == listing["files"][:4]
    assert service.load_file("visitor.npy").shape == (30, 17, 3)


@pytest.mark.parametrize("bad", ["../registry/index.json", "/etc/passwd", "notes.txt", "075/nm-09/000/000.pkl", ""])
def test_unknown_or_unsafe_files(service, bad):
    with pytest.raises(KeyError):
        service.load_file(bad)


def test_symlink_out_of_data_root_is_rejected(tmp_path, service):
    outside = tmp_path / "outside.npy"
    np.save(outside, np.zeros((30, 17, 3), dtype=np.float32))
    try:
        (service.settings.data_root / "escape.npy").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable on this host: {exc}")
    assert "escape.npy" not in service.files()["files"]
    with pytest.raises(KeyError):
        service.load_file("escape.npy")


def test_register_then_query_only_registered_people(service):
    register_four(service)
    result = service.query("gaitgraph2", file="077/nm-05/180/180.pkl", top_k=3)
    assert result["predicted_person"] == "077"
    assert [m["rank"] for m in result["matches"]] == [1, 2, 3]
    assert result["matches"][0]["closest_clip"] == "077/nm-01/090/090.pkl"
    assert result["registered_persons"] == 4 and result["registered_clips"] == 4
    assert result["probe"] == {"source": "077/nm-05/180/180.pkl", "frames": result["probe"]["frames"]}


def test_person_score_is_closest_registered_clip(service):
    service.register("075", files=["075/nm-01/000/000.pkl", "075/nm-01/180/180.pkl"])
    service.register("076", files=["076/nm-01/090/090.pkl"])
    result = service.query("gaitgraph1", file="075/nm-05/180/180.pkl", top_k=5)
    assert [m["person_id"] for m in result["matches"]] == ["075", "076"]
    assert result["matches"][0]["closest_clip"] == "075/nm-01/180/180.pkl"
    assert result["registered_persons"] == 2 and result["registered_clips"] == 3


def test_register_upload_and_duplicate_and_delete(service):
    skeleton = service.load_file("078/nm-05/000/000.pkl").tolist()
    created = service.register("visitor-1", skeletons=[skeleton])
    assert created["person_id"] == "visitor-1" and created["clips"][0]["source"] == "upload"
    assert service.query("gaitgraph2", skeleton=skeleton, top_k=1)["predicted_person"] == "visitor-1"
    with pytest.raises(FileExistsError):
        service.register("visitor-1", files=["075/nm-01/090/090.pkl"])
    service.delete_person("visitor-1")
    assert service.persons() == []
    with pytest.raises(KeyError):
        service.delete_person("visitor-1")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"person_id": "../x", "files": ["075/nm-01/090/090.pkl"]},
        {"person_id": "ok"},
        {"person_id": "ok", "files": []},
        {"person_id": "ok", "files": ["075/nm-01/090/090.pkl"], "skeletons": [np.zeros((5, 17, 3)).tolist()]},
    ],
)
def test_register_validation(service, kwargs):
    with pytest.raises(ValueError):
        service.register(**kwargs)
    assert service.persons() == []


@pytest.mark.parametrize(
    "bad", [np.zeros((10, 18, 3)), np.zeros((0, 17, 3)), np.zeros((501, 17, 3)), np.full((10, 17, 3), np.nan)]
)
def test_upload_validation(service, bad):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    with pytest.raises(ValueError):
        service.query("gaitgraph2", skeleton=bad.tolist())


def test_registry_survives_restart_without_reembedding(settings_file, service):
    register_four(service)
    service.close()
    before = FakeWorker.calls
    again = started(settings_file)
    assert FakeWorker.calls == before
    assert [p["person_id"] for p in again.persons()] == SUBJECTS
    assert again.query("gaitgraph1", file="076/nm-05/000/000.pkl")["predicted_person"] == "076"
    again.close()


def test_new_checkpoint_reembeds_stored_skeletons(settings_file, service):
    register_four(service)
    service.close()
    FakeWorker.sha = "other"
    before = FakeWorker.calls
    again = started(settings_file)
    assert FakeWorker.calls == before + 2 * len(SUBJECTS)
    assert again.query("gaitgraph2", file="078/nm-05/090/090.pkl")["predicted_person"] == "078"
    again.close()


def test_reregistering_a_deleted_person_ignores_old_vectors(settings_file, service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    service.register("077", files=["077/nm-01/090/090.pkl"])
    service.delete_person("075")
    service.register("075", files=["076/nm-01/090/090.pkl"])
    assert Registry(service.settings.registry_dir).persons["075"]["clips"][0]["source"] == "076/nm-01/090/090.pkl"
    result = service.query("gaitgraph1", file="076/nm-05/000/000.pkl", top_k=5)
    assert result["predicted_person"] == "075" and result["registered_clips"] == 2


def test_embeddings_are_recomputed_when_model_settings_change(settings_file, service):
    register_four(service)
    service.close()
    FakeWorker.tta = False
    before = FakeWorker.calls
    again = started(settings_file)
    assert FakeWorker.calls == before + 2 * len(SUBJECTS)
    again.close()


def test_registration_needs_every_model_ready(settings_file):
    service = GaitService(load_settings(settings_file), worker_factory=BrokenWorker)
    service.start(wait=True)
    health = service.health()
    assert health["status"] == "error" and health["models"]["gaitgraph2"]["status"] == "error"
    with pytest.raises(NotReadyError):
        service.register("075", files=["075/nm-01/090/090.pkl"])
    assert service.persons() == []
    assert json.loads((service.settings.registry_dir / "index.json").read_text())["persons"] == {}


def test_registries_in_different_folders_are_independent(tmp_path, settings_file, service):
    register_four(service)
    other = started(with_values(tmp_path, settings_file, registry_dir=str(tmp_path / "experiment")))
    assert other.persons() == [] and other.health()["registry"]["persons"] == 0
    other.register("visitor", files=["visitor.npy"])
    assert [p["person_id"] for p in service.persons()] == SUBJECTS
    other.close()


def test_registry_inside_data_root_is_rejected(tmp_path, settings_file):
    bad = with_values(tmp_path, settings_file, registry_dir=str(tmp_path / "data" / "registry"))
    with pytest.raises(ValueError, match="registry_dir"):
        GaitService(load_settings(bad), worker_factory=FakeWorker)


def test_oversized_file_is_rejected(tmp_path, settings_file):
    service = GaitService(
        load_settings(with_values(tmp_path, settings_file, max_file_mb=0.001)), worker_factory=FakeWorker
    )
    with pytest.raises(ValueError, match="larger than"):
        service.load_file("075/nm-01/090/090.pkl")


def test_health_answers_while_a_registration_is_embedding(service):
    release, entered = threading.Event(), threading.Event()
    worker = service.states["gaitgraph2"].worker
    original = worker.embed

    def slow_embed(skeletons):
        entered.set()
        release.wait(10)
        return original(skeletons)

    worker.embed = slow_embed
    registering = threading.Thread(target=service.register, args=("075",), kwargs={"files": ["075/nm-01/090/090.pkl"]})
    registering.start()
    assert entered.wait(5)
    answered = []
    checking = threading.Thread(target=lambda: answered.append(service.health()))
    checking.start()
    checking.join(2)
    release.set()
    registering.join(10)
    assert answered and answered[0]["registry"]["persons"] == 0
    assert [p["person_id"] for p in service.persons()] == ["075"]


def test_startup_removes_files_the_index_does_not_reference(settings_file, service):
    register_four(service)
    service.close()
    root = service.settings.registry_dir
    orphan = root / "skeletons" / "ghost" / "000000000000.npy"
    orphan.parent.mkdir(parents=True)
    np.save(orphan, np.zeros((5, 17, 3), dtype=np.float32))
    cache = next((root / "embeddings").glob("gaitgraph1_*.npz"))
    with np.load(cache) as stored:
        keys, vectors = list(stored["keys"]), stored["vectors"]
    np.savez(cache, keys=np.array(keys + ["ghost/000000000000"]), vectors=np.vstack([vectors, vectors[:1]]))
    again = started(settings_file)
    assert not orphan.parent.exists()
    with np.load(cache) as stored:
        assert "ghost/000000000000" not in set(stored["keys"].tolist())
    assert [p["person_id"] for p in again.persons()] == SUBJECTS
    again.close()


def test_malformed_model_output_is_a_server_error(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    client = TestClient(create_app(service, start=False), raise_server_exceptions=False)
    service.states["gaitgraph1"].worker.embed = lambda skeletons: np.zeros((len(skeletons), 3))
    response = client.post("/api/v1/query", json={"model": "gaitgraph1", "file": "075/nm-05/090/090.pkl"})
    assert response.status_code == 500 and "shaped (1, 3)" in response.json()["detail"]


def test_not_ready_model(settings_file):
    service = GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    with pytest.raises(NotReadyError):
        service.query("gaitgraph2", file="075/nm-05/090/090.pkl")


def test_missing_data_root_is_rejected(tmp_path, settings_file):
    values = yaml.safe_load(settings_file.read_text())
    values["data_root"] = str(tmp_path / "absent")
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="data_root"):
        GaitService(load_settings(bad), worker_factory=FakeWorker)


def test_http_endpoints(service):
    client = TestClient(create_app(service, start=False))
    base = "/api/v1"
    health = client.get(f"{base}/health").json()
    assert health["status"] == "ready" and health["registry"]["persons"] == 0
    assert health["models"]["gaitgraph2"]["status"] == "ready"
    page = client.get(f"{base}/files", params={"offset": 1, "limit": 1}).json()
    assert page["offset"] == 1 and len(page["files"]) == 1
    assert client.get(f"{base}/files", params={"prefix": "075/nm-01/"}).json()["total"] == len(VIEWS)
    assert client.get(f"{base}/files/075/nm-05/090/090.pkl").json()["shape"][1:] == [17, 3]
    assert client.get(f"{base}/files/../registry/index.json").status_code == 404
    query = {"model": "gaitgraph2", "file": "075/nm-05/000/000.pkl"}
    assert client.post(f"{base}/query", json=query).status_code == 409

    created = client.post(f"{base}/registry/persons", json={"person_id": "075", "files": ["075/nm-01/090/090.pkl"]})
    assert created.status_code == 201 and created.json()["clips"][0]["source"] == "075/nm-01/090/090.pkl"
    duplicate = client.post(f"{base}/registry/persons", json={"person_id": "075", "files": ["075/nm-01/000/000.pkl"]})
    assert duplicate.status_code == 409
    skeleton = client.get(f"{base}/files/076/nm-01/090/090.pkl").json()["skeleton"]
    assert (
        client.post(f"{base}/registry/persons", json={"person_id": "076", "skeletons": [skeleton]}).status_code == 201
    )
    assert [p["person_id"] for p in client.get(f"{base}/registry/persons").json()] == ["075", "076"]

    body = client.post(f"{base}/query", json={**query, "top_k": 2}).json()
    assert body["predicted_person"] == "075" and len(body["matches"]) == 2
    assert client.post(f"{base}/query", json={"model": "gaitgraph2"}).status_code == 422
    assert client.post(f"{base}/query", json={**query, "model": "nope"}).status_code == 404
    bad_skeleton = {"model": "gaitgraph1", "skeleton": [[[1, 2, 3]]]}
    assert client.post(f"{base}/query", json=bad_skeleton).status_code == 422
    assert client.post(f"{base}/registry/persons", json={"person_id": "a b", "files": ["x"]}).status_code == 422
    assert client.post(f"{base}/registry/persons", json={"person_id": "x", "files": ["no.pkl"]}).status_code == 404

    assert client.delete(f"{base}/registry/persons/075").status_code == 204
    assert client.delete(f"{base}/registry/persons/075").status_code == 404
    assert json.loads(client.get(f"{base}/health").content)["registry"] == {"persons": 1, "clips": 1}


@pytest.mark.skipif(not os.environ.get("GAIT_API_TEST_CONFIG"), reason="Set GAIT_API_TEST_CONFIG to real API settings")
def test_real_models_register_and_query(tmp_path):
    settings = load_settings(Path(os.environ["GAIT_API_TEST_CONFIG"]))
    settings = dataclasses.replace(settings, registry_dir=tmp_path / "registry")
    service = GaitService(settings)
    try:
        service.start(wait=True)
        for model in service.health()["models"].values():
            assert model["status"] == "ready", model["error"]
        service.register("075", files=["075/nm-01/090/090.pkl"])
        service.register("076", files=["076/nm-01/090/090.pkl"])
        for model_id in service.states:
            assert service.query(model_id, file="075/nm-05/090/090.pkl")["matches"]
    finally:
        service.close()


def test_fresh_registry_writes_an_empty_index(tmp_path):
    registry = Registry(tmp_path / "new")
    assert registry.persons == {}
    assert json.loads((tmp_path / "new" / "index.json").read_text())["persons"] == {}


def test_missing_index_with_stored_data_refuses_to_start(settings_file, service):
    register_four(service)
    service.close()
    root = service.settings.registry_dir
    before = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())
    (root / "index.json").rename(root / "index.moved.json")
    with pytest.raises(ValueError, match="no index.json"):
        GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    after = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())
    assert [p for p in after if p.name != "index.moved.json"] == [p for p in before if p.name != "index.json"]


def test_unreadable_index_refuses_to_start(settings_file, service):
    register_four(service)
    service.close()
    root = service.settings.registry_dir
    (root / "index.json").write_text("{not json")
    files = len(list((root / "skeletons").rglob("*.npy")))
    with pytest.raises(ValueError, match="cannot be read"):
        GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    assert len(list((root / "skeletons").rglob("*.npy"))) == files == len(SUBJECTS)


def test_interrupted_first_registration_still_starts(tmp_path):
    registry = Registry(tmp_path / "reg")
    orphan = tmp_path / "reg" / "skeletons" / "075" / "0123456789ab.npy"
    orphan.parent.mkdir(parents=True)
    np.save(orphan, np.zeros((5, 17, 3), dtype=np.float32))
    assert Registry(tmp_path / "reg").persons == registry.persons == {}
    assert not orphan.exists()


def test_registered_clips_are_identified_and_retrievable(service):
    first = service.load_file("075/nm-01/000/000.pkl")
    second = service.load_file("075/nm-01/180/180.pkl")
    created = service.register("075", skeletons=[first.tolist(), second.tolist()])
    ids = [c["clip_id"] for c in created["clips"]]
    assert len(set(ids)) == 2 and all(c["source"] == "upload" for c in created["clips"])
    top = service.query("gaitgraph1", file="075/nm-05/180/180.pkl", top_k=1)["matches"][0]
    assert top["clip_id"] == ids[1]
    client = TestClient(create_app(service, start=False))
    stored = client.get(f"/api/v1/registry/persons/075/clips/{ids[1]}").json()
    assert stored["source"] == "upload" and np.allclose(stored["skeleton"], second)
    assert client.get("/api/v1/registry/persons/075/clips/000000000000").status_code == 404
    assert client.get("/api/v1/registry/persons/076/clips/" + ids[0]).status_code == 404
    assert client.get("/api/v1/registry/persons/075/clips/../index").status_code in (404, 422)
    assert client.get("/api/v1/registry/persons/075/clips/NOT-HEX").status_code == 422


def test_index_pointing_to_a_missing_skeleton_refuses_to_start(settings_file, service):
    register_four(service)
    service.close()
    root = service.settings.registry_dir
    victim = next((root / "skeletons" / "076").glob("*.npy"))
    victim.unlink()
    remaining = sorted(p for p in root.rglob("*") if p.is_file())
    with pytest.raises(ValueError, match="missing"):
        GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    assert sorted(p for p in root.rglob("*") if p.is_file()) == remaining


def test_file_listing_is_cached_until_refreshed(service):
    before = service.files()["total"]
    np.save(service.settings.data_root / "added.npy", np.zeros((5, 17, 3), dtype=np.float32))
    assert service.files()["total"] == before
    client = TestClient(create_app(service, start=False))
    refreshed = client.get("/api/v1/files", params={"refresh": True, "prefix": "added"}).json()
    assert refreshed["files"] == ["added.npy"] and service.files()["total"] == before + 1
