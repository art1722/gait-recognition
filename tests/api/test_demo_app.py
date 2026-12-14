"""Streamlit demo against the real FastAPI app, with synthetic models on a small CASIA-B-style folder."""

import pickle

import numpy as np
import pytest
import requests
import yaml

pytest.importorskip("streamlit")
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from gaitrec.api.app import create_app
from gaitrec.api.service import GaitService
from gaitrec.api.settings import REPO_ROOT, load_settings

APP = str(REPO_ROOT / "apps/api_demo/app.py")
SUBJECTS = ["075", "076", "077"]
SEQUENCES = ["nm-01", "nm-05"]
VIEWS = ["000", "090", "180"]


class Worker:
    def __init__(self, spec, device, threads):
        self.spec = spec

    def wait_ready(self):
        return {"approach": self.spec.approach, "embedding_dim": 2, "checkpoint_sha256": "demo", "precision": "fp32"}

    def embed(self, skeletons):
        return np.stack([[s[:, :, 0].mean(), 0.01 * s[:, :, 1].mean()] for s in skeletons]).astype(np.float32)

    def close(self):
        pass


def skeleton(subject, view, frames=30):
    rng = np.random.default_rng(int(subject) * 1000 + int(view))
    array = np.zeros((frames, 17, 3), dtype=np.float32)
    array[:, :, 0] = int(subject) + rng.normal(0, 0.05, (frames, 17))
    array[:, :, 1] = int(view) / 180 + rng.normal(0, 0.01, (frames, 17))
    array[:, :, 2] = 0.9
    return array


def as_requests_response(response):
    converted = requests.Response()
    converted.status_code = response.status_code
    converted._content = response.content
    converted.headers.update(response.headers)
    converted.encoding = "utf-8"
    return converted


@pytest.fixture
def service(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for subject in SUBJECTS:
        for sequence in SEQUENCES:
            for view in VIEWS:
                path = data / subject / sequence / view / f"{view}.pkl"
                path.parent.mkdir(parents=True)
                with path.open("wb") as stream:
                    pickle.dump(skeleton(subject, view), stream)
    config = yaml.safe_load((REPO_ROOT / "configs/api/local.yaml").read_text())
    config.update(data_root=str(data), registry_dir=str(tmp_path / "registry"), device="cpu")
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump(config))
    service = GaitService(load_settings(settings), worker_factory=Worker)
    service.start(wait=True)
    client = TestClient(create_app(service, start=False))

    def route(method, url, timeout=None, **kwargs):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        return as_requests_response(client.request(method, path, **kwargs))

    monkeypatch.setattr(requests, "request", route)
    st.cache_data.clear()
    yield service
    service.close()


def started():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    return app


def texts(elements):
    return [element.value for element in elements]


def test_sidebar_shows_readiness_and_empty_registry(service):
    app = started()
    assert any("ready" in t for t in texts(app.sidebar.success))
    assert any("Nobody is registered" in t for t in texts(app.info))


def test_register_then_delete_with_no_content_response(service):
    app = started()
    assert app.text_input(key="register-person").value == "075"
    app.button(key="register").click().run()
    assert not app.exception and not app.error
    assert any("Registered 075 with 1 clip" in t for t in texts(app.success))
    assert [p["person_id"] for p in service.persons()] == ["075"]
    assert service.persons()[0]["clips"][0]["source"] == "075/nm-01/090/090.pkl"

    app.checkbox(key="delete-confirm").check().run()
    app.button(key="delete").click().run()
    assert not app.exception and not app.error
    assert any("Deleted 075" in t for t in texts(app.success))
    assert service.persons() == []


def test_group_registration_skips_and_warns(service):
    service.register("076", files=["076/nm-05/000/000.pkl"])
    app = started()
    assert app.selectbox(key="group-from").value == "075" and app.selectbox(key="group-to").value == "077"
    assert any("different clip" in t for t in texts(app.warning))
    app.button(key="group-register").click().run()
    assert not app.exception and not app.error
    assert any("Registered 2" in t and "different clip 1" in t for t in texts(app.success))
    sources = {p["person_id"]: [c["source"] for c in p["clips"]] for p in service.persons()}
    assert sources == {
        "075": ["075/nm-01/090/090.pkl"],
        "076": ["076/nm-05/000/000.pkl"],
        "077": ["077/nm-01/090/090.pkl"],
    }


def test_query_compares_models_side_by_side(service):
    for subject in SUBJECTS:
        service.register(subject, files=[f"{subject}/nm-01/090/090.pkl"])
    app = started()
    app.selectbox(key="query-subject").select("076")
    app.selectbox(key="query-sequence").select("nm-05")
    app.selectbox(key="query-view").select("180")
    app.button(key="query").click().run()
    assert not app.exception and not app.error
    assert [m.value for m in app.metric] == ["076 ✅", "076 ✅"]
    assert any("The models agree: 076" in t for t in texts(app.success))
    assert not any("Self-match" in t for t in texts(app.warning))

    app.selectbox(key="query-subject").select("075")
    app.selectbox(key="query-sequence").select("nm-01")
    app.selectbox(key="query-view").select("090")
    app.button(key="query").click().run()
    assert any("Self-match" in t for t in texts(app.warning))


def test_query_result_survives_an_unrelated_rerun(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    app = started()
    app.button(key="query").click().run()
    assert len(app.metric) == 2
    app.slider(key="query-top-k").set_value(3).run()
    assert len(app.metric) == 2


def test_closest_uploaded_clip_is_shown(service):
    service.register("077", skeletons=[skeleton("077", "000").tolist(), skeleton("077", "180").tolist()])
    app = started()
    app.selectbox(key="query-subject").select("077")
    app.selectbox(key="query-sequence").select("nm-05")
    app.selectbox(key="query-view").select("180")
    app.button(key="query").click().run()
    assert not app.exception and not app.error
    specs = [c.proto.spec for c in app.get("plotly_chart")]
    charts = [spec for spec in specs if "Closest registered clip: 077" in spec and "upload" in spec]
    assert len(charts) == 2


def test_unregistered_subject_shows_no_correctness(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    app = started()
    app.selectbox(key="query-subject").select("077")
    app.button(key="query").click().run()
    assert any("Subject 077" in t and "not registered" in t for t in texts(app.warning))
    assert all("✅" not in m.value and "❌" not in m.value for m in app.metric)
