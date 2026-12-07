"""NM/BG/CL condition evaluation: NM agrees with the NM pipeline; BG/CL omissions are reported, not fatal."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from gaitrec.gaitgraph2.conditions import discover_condition_records, rank1_by_condition
from gaitrec.gaitgraph2.constants import BG_SEQUENCES, CL_SEQUENCES, NM_SEQUENCES
from gaitrec.gaitgraph2.evaluate import rank1_nm

VIEWS = [f"{i:03d}" for i in range(0, 181, 18)]
ALL = NM_SEQUENCES + BG_SEQUENCES + CL_SEQUENCES
SUBJECTS = ["075", "076", "077"]


def _write(root, subjects=SUBJECTS):
    for s in subjects:
        for q in ALL:
            for v in VIEWS:
                p = Path(root) / s / q / v / f"{v}.pkl"
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("wb") as f:
                    pickle.dump(np.ones((8, 17, 3), np.float32), f)


def _embeddings(records, seed=0):
    rng = np.random.default_rng(seed)
    centre = {s: rng.normal(size=16) for s in SUBJECTS}
    noise = {"nm": 0.3, "bg": 0.8, "cl": 1.2}
    return np.stack([centre[r["subject"]] + rng.normal(scale=noise[r["sequence"][:2]], size=16) for r in records])


def test_nm_matches_existing_nm_protocol(tmp_path):
    _write(tmp_path)
    records, _ = discover_condition_records(tmp_path, SUBJECTS)
    emb = _embeddings(records)
    nm_idx = [i for i, r in enumerate(records) if r["sequence"] in NM_SEQUENCES]
    reference = rank1_nm(emb[nm_idx], [records[i] for i in nm_idx])
    result = rank1_by_condition(emb, records, "nm")
    assert result["mean"] == pytest.approx(reference["mean"])
    assert np.allclose(result["by_probe"], reference["by_probe"])


def test_conditions_count_their_own_probes(tmp_path):
    _write(tmp_path)
    records, coverage = discover_condition_records(tmp_path, SUBJECTS)
    emb = _embeddings(records)
    for condition in ("nm", "bg", "cl"):
        result = rank1_by_condition(emb, records, condition)
        assert len(result["predictions"]) == 10 * coverage[condition]["available_probes"]
        assert {p["probe_sequence"][:2] for p in result["predictions"]} == {condition}
        assert 0 <= result["mean"] <= 100


def test_missing_bg_clip_is_reported_and_skipped(tmp_path):
    _write(tmp_path)
    (tmp_path / "076/bg-02/090/090.pkl").unlink()
    records, coverage = discover_condition_records(tmp_path, SUBJECTS)
    assert coverage["bg"]["missing"] == ["076/bg-02/090/090.pkl"]
    assert coverage["bg"]["available_probes"] == coverage["bg"]["expected_probes"] - 1
    result = rank1_by_condition(_embeddings(records), records, "bg")
    assert len(result["predictions"]) == 10 * coverage["bg"]["available_probes"]


def test_missing_nm_clip_must_be_declared(tmp_path):
    _write(tmp_path)
    (tmp_path / "075/nm-01/000/000.pkl").unlink()
    with pytest.raises(FileNotFoundError):
        discover_condition_records(tmp_path, SUBJECTS)
    records, coverage = discover_condition_records(tmp_path, SUBJECTS, ["075/nm-01/000/000.pkl"])
    assert coverage["gallery"]["missing"] == ["075/nm-01/000/000.pkl"]
    with pytest.raises(ValueError):
        discover_condition_records(tmp_path, SUBJECTS, ["075/nm-01/000/000.pkl", "076/nm-02/018/018.pkl"])


def test_identity_without_gallery_view_is_refused(tmp_path):
    _write(tmp_path)
    missing = [f"077/nm-0{i}/036/036.pkl" for i in range(1, 5)]
    for relative in missing:
        (tmp_path / relative).unlink()
    with pytest.raises(ValueError):
        discover_condition_records(tmp_path, SUBJECTS, missing)
