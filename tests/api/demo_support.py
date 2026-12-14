"""Fixture and helpers that run the Streamlit client against the FastAPI app with synthetic models."""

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
