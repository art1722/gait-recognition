"""API service and endpoints with an in-process fake model on a small synthetic NM split."""

import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from gaitrec.api.app import create_app
from gaitrec.api.service import GaitService, NotReadyError
from gaitrec.api.settings import REPO_ROOT, load_settings
from gaitrec.gaitgraph1.evaluate import evaluate_casia_b_rank1
from gaitrec.gaitgraph2.evaluate import rank1_nm

VIEWS = [f"{v:03d}" for v in range(0, 181, 18)]
SEQUENCES = [f"nm-{i:02d}" for i in range(1, 7)]
DEV_EVAL = [f"{i:03d}" for i in range(60, 75)]


def write_split(root, subjects=DEV_EVAL):
    rng = np.random.default_rng(0)
    for subject in subjects:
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


class FakeWorker:
    calls = 0

    def __init__(self, spec, device, threads):
        self.spec = spec

    def wait_ready(self):
        return {"approach": self.spec.approach, "embedding_dim": 2, "checkpoint_sha256": "fake"}

    def embed(self, skeletons):
        FakeWorker.calls += 1
        return np.stack([[s[:, :, 0].mean(), 0.01 * s[:, :, 1].mean()] for s in skeletons]).astype(np.float32)

    def close(self):
        pass


@pytest.fixture
def settings_file(tmp_path):
    write_split(tmp_path / "data")
    values = {
        "data_root": str(tmp_path / "data"),
        "split": "dev",
        "cache_dir": str(tmp_path / "cache"),
        "device": "cpu",
        "max_frames": 500,
        "models": {
            "gaitgraph1": {
                "approach": "gaitgraph1",
                "checkpoint": "x.pth",
                "config": "configs/gaitgraph1/smoke.yaml",
                "split": "dev",
            },
            "gaitgraph2": {"approach": "gaitgraph2", "checkpoint": "x.pt", "assets_dir": "external/gaitgraph2_v0.1"},
        },
    }
    path = tmp_path / "api.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


@pytest.fixture
def service(settings_file):
    service = GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    service.start(wait=True)
    yield service
    service.close()


def test_committed_settings_load():
    settings = load_settings(REPO_ROOT / "configs/api/local.yaml")
    assert settings.split == "final" and set(settings.models) == {"gaitgraph1", "gaitgraph2"}
    assert settings.models["gaitgraph1"].config == REPO_ROOT / "configs/gaitgraph1/gaitgraph_300_100.yaml"
    assert settings.data_root == (REPO_ROOT / "../data/CASIA-B_HRNet").resolve()


def test_docker_settings_match_local_except_container_paths():
    local = yaml.safe_load((REPO_ROOT / "configs/api/local.yaml").read_text())
    docker = yaml.safe_load((REPO_ROOT / "configs/api/docker.yaml").read_text())
    assert docker.pop("data_root") == "/data/CASIA-B_HRNet" and docker.pop("device") == "cpu"
    local.pop("data_root"), local.pop("device")
    assert docker == local
    assert load_settings(REPO_ROOT / "configs/api/docker.yaml").data_root.as_posix().endswith("/data/CASIA-B_HRNet")


def test_settings_reject_unknown_keys(tmp_path, settings_file):
    values = yaml.safe_load(settings_file.read_text())
    values["models"]["gaitgraph2"]["sequence_lenght"] = 60
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="sequence_lenght"):
        load_settings(bad)


def test_split_index_and_cache_reuse(settings_file, service):
    assert len(service.records) == 15 * 66 and len(service.gallery) == 15 * 44
    assert all(m["status"] == "ready" for m in service.models())
    before = FakeWorker.calls
    again = GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    again.start(wait=True)
    assert FakeWorker.calls == before
    assert np.array_equal(again.states["gaitgraph2"].embeddings, service.states["gaitgraph2"].embeddings)


def test_identify_dataset_probe_follows_cross_view_protocol(service):
    result = service.identify("gaitgraph2", "061/nm-05/090", top_k=3)
    assert result["predicted_subject"] == "061" and result["correct"]
    assert all(m["view"] != "090" for m in result["matches"])
    assert result["gallery_size"] == 15 * 4 * 10
    one_view = service.identify("gaitgraph2", "061/nm-05/090", top_k=1, gallery_view="018")
    assert one_view["matches"][0]["view"] == "018" and one_view["gallery_size"] == 15 * 4


def test_gallery_probe_does_not_match_itself(service):
    result = service.identify("gaitgraph1", "062/nm-01/036", top_k=50, exclude_same_view=False)
    assert "062/nm-01/036" not in {m["clip_id"] for m in result["matches"]}


def test_upload_and_enrolment(service):
    skeleton = service.skeleton("063/nm-06/144")
    upload = service.identify("gaitgraph2", skeleton=skeleton.tolist(), top_k=1)
    assert upload["predicted_subject"] == "063" and upload["probe"]["source"] == "upload"
    enrollment = service.enroll("gaitgraph2", "visitor", skeleton.tolist())
    again = service.identify("gaitgraph2", skeleton=skeleton.tolist(), top_k=1)
    assert again["matches"][0]["subject"] == "visitor"
    assert again["matches"][0]["enrollment_id"] == enrollment["id"]
    assert service.identify("gaitgraph1", skeleton=skeleton.tolist(), top_k=1)["matches"][0]["enrollment_id"] is None
    service.delete_enrollment("gaitgraph2", enrollment["id"])
    assert service.enrollments("gaitgraph2") == []


@pytest.mark.parametrize("bad", ["../../etc/passwd", "001/nm-05/090", "061/bg-01/090", "061/nm-05/091", ""])
def test_unknown_or_unsafe_clip_ids(service, bad):
    with pytest.raises(KeyError):
        service.identify("gaitgraph2", bad)


@pytest.mark.parametrize(
    "bad", [np.zeros((10, 18, 3)), np.zeros((0, 17, 3)), np.zeros((501, 17, 3)), np.full((10, 17, 3), np.nan)]
)
def test_upload_validation(service, bad):
    with pytest.raises(ValueError):
        service.embed("gaitgraph2", skeleton=bad.tolist())


def test_not_ready_model(settings_file):
    service = GaitService(load_settings(settings_file), worker_factory=FakeWorker)
    with pytest.raises(NotReadyError):
        service.identify("gaitgraph2", "061/nm-05/090")


def test_evaluate_uses_shared_rank1(service):
    result = service.evaluate("gaitgraph1")
    expected = rank1_nm(service.states["gaitgraph1"].embeddings, service.records)
    assert result["nm_rank1_percent"] == expected["mean"] == 100.0
    assert list(result["by_probe_view"]) == VIEWS


def test_shared_rank1_equals_gaitgraph1_nm_rank1():
    rng = np.random.default_rng(3)
    records = [{"subject": s, "sequence": q, "view": v} for s in DEV_EVAL for q in SEQUENCES for v in VIEWS]
    embeddings = rng.normal(size=(len(records), 8)).astype(np.float32)
    shared = rank1_nm(embeddings, records)
    keyed = {(int(r["subject"]), 0, int(r["sequence"][-1]), int(r["view"])): e for r, e in zip(records, embeddings)}
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
        own = evaluate_casia_b_rank1(keyed)
    assert np.allclose(shared["by_probe"], own["rank1_by_view"][0] * 100)
    assert np.isclose(shared["mean"], own["rank1_means"][0] * 100)


def test_http_endpoints(service):
    client = TestClient(create_app(service, start=False))
    base = "/api/v1"
    assert client.get(f"{base}/health").json()["models"] == {"gaitgraph1": "ready", "gaitgraph2": "ready"}
    assert [m["id"] for m in client.get(f"{base}/models").json()] == ["gaitgraph1", "gaitgraph2"]
    assert client.get(f"{base}/models/gaitgraph2").json()["status"] == "ready"
    assert client.get(f"{base}/models/nope").status_code == 404
    assert len(client.get(f"{base}/clips", params={"role": "probe", "subject": "061"}).json()["clips"]) == 22
    assert client.get(f"{base}/clips/061/nm-05/090").json()["shape"][1:] == [17, 3]
    assert client.get(f"{base}/clips/001/nm-05/090").status_code == 404
    body = client.post(
        f"{base}/models/gaitgraph2/identifications", json={"clip_id": "061/nm-05/090", "top_k": 2}
    ).json()
    assert body["correct"] and len(body["matches"]) == 2
    embedding = client.post(f"{base}/models/gaitgraph1/embeddings", json={"clip_id": "061/nm-05/090"}).json()
    assert embedding["dimension"] == 2
    assert client.post(f"{base}/models/gaitgraph2/identifications", json={}).status_code == 422
    assert client.post(f"{base}/models/nope/identifications", json={"clip_id": "061/nm-05/090"}).status_code == 404
    assert client.post(f"{base}/models/gaitgraph2/embeddings", json={"skeleton": [[[1, 2, 3]]]}).status_code == 422
    assert client.get(f"{base}/models/gaitgraph2/evaluation").json()["nm_rank1_percent"] == 100.0

    skeleton = client.get(f"{base}/clips/063/nm-06/144").json()["skeleton"]
    created = client.post(f"{base}/models/gaitgraph2/enrollments", json={"label": "visitor", "skeleton": skeleton})
    assert created.status_code == 201
    location = created.headers["location"]
    assert location == f"{base}/models/gaitgraph2/enrollments/{created.json()['id']}"
    assert client.get(location).json()["label"] == "visitor"
    assert [e["id"] for e in client.get(f"{base}/models/gaitgraph2/enrollments").json()] == [created.json()["id"]]
    assert client.delete(location).status_code == 204
    assert client.get(location).status_code == 404
    assert client.delete(location).status_code == 404


@pytest.mark.skipif(not os.environ.get("GAIT_API_TEST_CONFIG"), reason="Set GAIT_API_TEST_CONFIG to real API settings")
def test_real_models_load_and_identify():
    service = GaitService(load_settings(Path(os.environ["GAIT_API_TEST_CONFIG"])))
    try:
        service.start(wait=True)
        for model in service.models():
            assert model["status"] == "ready", model["error"]
            probe = service.clips(role="probe")[0]["clip_id"]
            assert service.identify(model["id"], probe)["matches"]
    finally:
        service.close()
