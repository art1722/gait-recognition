"""Registry scenario script against the real FastAPI app with synthetic models."""

import csv
import importlib.util
import json

import pytest

from gaitrec.api.settings import REPO_ROOT

spec = importlib.util.spec_from_file_location("registry_scenario", REPO_ROOT / "scripts/registry_scenario.py")
scenario = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scenario)

ARGS = ["--subjects", "075-077", "--probe-sequences", "nm-05", "nm-06", "--views", "000", "090", "180"]


def test_registers_queries_and_reports(service, tmp_path):
    output = tmp_path / "out"
    summary = scenario.main([*ARGS, "--output", str(output)])
    assert [p["person_id"] for p in service.persons()] == ["075", "076", "077"]
    assert set(summary) == {"gaitgraph1", "gaitgraph2"}
    for result in summary.values():
        assert result["overall"] == {"correct": 9, "queries": 9, "rank1": 100.0}
        assert result["same_view"]["queries"] == 3 and result["cross_view"]["queries"] == 6
        assert result["missing_files"] == 9 and result["errors"] == 0
        assert result["confusion"]["076"] == {"075": 0, "076": 3, "077": 0}
    rows = list(csv.DictReader((output / "queries.csv").open(encoding="utf-8")))
    assert len(rows) == 36 and sum(r["status"] == "ok" for r in rows) == 18
    assert {"summary.json", "summary.md", "confusion_gaitgraph1.csv", "confusion_gaitgraph2.csv"} <= {
        p.name for p in output.iterdir()
    }
    meta = json.loads((output / "summary.json").read_text())["meta"]
    assert meta["registered_now"] == {s: f"{s}/nm-01/090/090.pkl" for s in ["075", "076", "077"]}
    assert "Same view | 100.0 (3/3)" in (output / "summary.md").read_text(encoding="utf-8")


def test_reuses_people_already_registered_with_the_planned_clip(service, tmp_path):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    scenario.main([*ARGS, "--models", "gaitgraph2", "--output", str(tmp_path / "out")])
    meta = json.loads((tmp_path / "out/summary.json").read_text())["meta"]
    assert sorted(meta["registered_now"]) == ["076", "077"]
    assert list(meta["models"]) == ["gaitgraph2"]


def test_refuses_a_registry_with_other_clips(service, tmp_path):
    service.register("076", files=["076/nm-05/000/000.pkl"])
    with pytest.raises(SystemExit, match="076"):
        scenario.main([*ARGS, "--output", str(tmp_path / "out")])
    assert [p["person_id"] for p in service.persons()] == ["076"]
    assert not (tmp_path / "out").exists()


def test_leaves_out_subjects_without_the_registered_clip(service, tmp_path):
    (tmp_path / "data/077/nm-01/090/090.pkl").unlink()
    summary = scenario.main([*ARGS, "--output", str(tmp_path / "out")])
    assert [p["person_id"] for p in service.persons()] == ["075", "076"]
    assert list(summary["gaitgraph1"]["confusion"]) == ["075", "076"]


def test_rejects_unknown_models(service, tmp_path):
    with pytest.raises(SystemExit, match="gaitmixer"):
        scenario.main([*ARGS, "--models", "gaitmixer", "--output", str(tmp_path / "out")])


def test_unreachable_api_gives_a_short_message(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise scenario.requests.ConnectionError("refused")

    monkeypatch.setattr(scenario.requests, "request", refuse)
    with pytest.raises(SystemExit, match=r"Cannot reach the API at http://127\.0\.0\.1:8000\. Start it first\."):
        scenario.main([*ARGS, "--output", str(tmp_path / "out")])
