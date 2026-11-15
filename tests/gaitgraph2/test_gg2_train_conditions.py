"""Training on NM/BG/CL while evaluation stays NM-only."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from gaitrec.gaitgraph2.config import GG2Config, train_sequences
from gaitrec.gaitgraph2.constants import BG_SEQUENCES, CL_SEQUENCES, NM_SEQUENCES
from gaitrec.gaitgraph2.data import audit_nm, discover_nm, discover_train, stage_nm, subject_splits
from gaitrec.gaitgraph2.pipeline import build_base_config

VIEWS = [f"{i:03d}" for i in range(0, 181, 18)]
ALL = NM_SEQUENCES + BG_SEQUENCES + CL_SEQUENCES


def _write(root, subjects, sequences, frames=12):
    rng = np.random.default_rng(0)
    for s in subjects:
        for q in sequences:
            for v in VIEWS:
                p = Path(root) / s / q / v / f"{v}.pkl"
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("wb") as f:
                    pickle.dump(rng.uniform(1, 200, (frames, 17, 3)).astype(np.float32), f)


def test_nm_training_discovery_matches_previous_discovery(tmp_path):
    _write(tmp_path, ["001", "002"], ALL)
    old = discover_nm(tmp_path, ["001", "002"])
    new = discover_train(tmp_path, ["001", "002"], NM_SEQUENCES)
    assert new == old
    assert audit_nm(new)[1]["data_sha256"] == audit_nm(old)[1]["data_sha256"]


def test_all_condition_discovery_and_nm_evaluation(tmp_path):
    _write(tmp_path, ["001", "002"], ALL)
    records = discover_train(tmp_path, ["001", "002"], ALL)
    assert len(records) == 2 * 10 * 11
    assert {r["sequence"] for r in records} == set(ALL)
    assert {r["sequence"] for r in discover_nm(tmp_path, ["001", "002"])} == set(NM_SEQUENCES)


def test_missing_training_clip_must_be_declared(tmp_path):
    _write(tmp_path, ["001", "002"], ALL)
    (tmp_path / "001/bg-02/090/090.pkl").unlink()
    with pytest.raises(FileNotFoundError):
        discover_train(tmp_path, ["001", "002"], ALL)
    records = discover_train(tmp_path, ["001", "002"], ALL, allowed_missing=["001/bg-02/090/090.pkl"])
    assert len(records) == 2 * 10 * 11 - 1
    with pytest.raises(ValueError):
        discover_train(tmp_path, ["001", "002"], ALL,
                       allowed_missing=["001/bg-02/090/090.pkl", "002/cl-01/000/000.pkl"])
    with pytest.raises(ValueError):
        discover_train(tmp_path, ["001", "002"], ALL, allowed_missing=["003/bg-01/000/000.pkl"])


def test_folder_staging_copies_requested_conditions(tmp_path):
    data = tmp_path / "project" / "CASIA-B_HRNet"
    _write(data, ["001"], ALL)
    nm_root, _ = stage_nm(tmp_path / "project", tmp_path / "ws", ["001"], "folder")
    all_root, _ = stage_nm(tmp_path / "project", tmp_path / "ws", ["001"], "folder", sequences=ALL)
    assert nm_root != all_root
    assert not (nm_root / "001/bg-01/000/000.pkl").exists()
    assert (all_root / "001/bg-01/000/000.pkl").exists()
    assert (all_root / "001/cl-02/180/180.pkl").exists()


def test_train_conditions_validation():
    assert train_sequences(GG2Config(train_conditions=["nm", "bg", "cl"]).validate()) == ALL
    assert train_sequences(GG2Config()) == NM_SEQUENCES
    for bad in [[], ["bg", "nm"], ["nm", "nm"], ["nm", "xx"], "nm"]:
        with pytest.raises(ValueError):
            GG2Config(train_conditions=bad).validate()
    with pytest.raises(ValueError):
        GG2Config(known_missing_train_clips=[1]).validate()


def test_fingerprint_keys_only_for_extra_conditions():
    t, e = subject_splits("dev")
    coverage = {"missing_clips": [], "policy": "p"}
    audit = {"data_sha256": "x"}
    default = build_base_config(GG2Config(), t, e, audit, audit, 244, coverage)
    assert "train_conditions" not in default and "train_missing_clips" not in default
    cfg = GG2Config(train_conditions=["nm", "bg", "cl"], known_missing_train_clips=["001/bg-02/090/090.pkl"])
    extended = build_base_config(cfg, t, e, audit, audit, 406, coverage)
    assert extended["train_conditions"] == ["nm", "bg", "cl"]
    assert extended["train_missing_clips"] == ["001/bg-02/090/090.pkl"]
    assert extended["gallery"] == ["nm-01", "nm-02", "nm-03", "nm-04"]
    assert extended["probe"] == ["nm-05", "nm-06"]
