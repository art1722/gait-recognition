"""GaitGraph2 V4 core logic without the official source: adapter, SupCon, Rank-1, data discovery."""

import pickle
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gaitrec.gaitgraph2.data import audit_nm, discover_nm, stage_nm  # noqa: E402
from gaitrec.gaitgraph2.evaluate import rank1_nm  # noqa: E402
from gaitrec.gaitgraph2.features import map_coco17  # noqa: E402
from gaitrec.gaitgraph2.train import supcon_euclidean  # noqa: E402

VIEWS = [f"{i:03d}" for i in range(0, 181, 18)]


def test_neck_midpoint_confidence_and_missing_shoulder():
    probe = np.zeros((5, 17, 3), dtype=np.float32)
    probe[:, :, 0], probe[:, :, 1], probe[:, :, 2] = 10, 20, .7
    probe[:, 5, :] = [100, 50, .8]
    probe[:, 6, :] = [80, 40, .6]
    out = map_coco17(probe)
    assert out.shape == (5, 18, 3)
    assert torch.allclose(out[:, 1], torch.tensor([90., 45., .6]).expand(5, 3))
    assert torch.equal(out[:, 0], torch.from_numpy(probe[:, 0]))      # nose stays first
    probe[0, 5] = 0
    assert not map_coco17(probe)[0, 1].any()                            # missing shoulder -> zero neck


def test_supcon_separates_identities():
    labels = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([[1., 0], [1, .01], [0, 1], [.01, 1]])
    bad = torch.tensor([[1., 0], [0, 1], [1, .01], [.01, 1]])
    assert supcon_euclidean(good, labels) < supcon_euclidean(bad, labels)
    with pytest.raises(ValueError):
        supcon_euclidean(good, torch.tensor([0, 1, 2, 3]))            # no positives


def _records(subjects):
    return [{"subject": s, "sequence": f"nm-0{q}", "view": v, "relative": f"{s}/nm-0{q}/{v}/{v}.pkl", "path": ""}
            for s in subjects for q in range(1, 7) for v in VIEWS]


def test_rank1_perfect_and_excludes_same_view():
    recs = _records(["001", "002", "003"])
    ids = {"001": 0, "002": 1, "003": 2}
    emb = np.eye(3, dtype=np.float32)[[ids[r["subject"]] for r in recs]]
    result = rank1_nm(emb, recs)
    assert result["mean"] == pytest.approx(100.0)
    assert np.isnan(np.diag(result["matrix"])).all()
    assert len(result["predictions"]) == 110 * 6                        # 11×10 pairs × 6 probes


def _write_dataset(root, subjects, frames=12):
    rng = np.random.default_rng(0)
    for s in subjects:
        for q in range(1, 7):
            for v in VIEWS:
                p = Path(root) / s / f"nm-0{q}" / v / f"{v}.pkl"
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("wb") as f:
                    pickle.dump(rng.uniform(1, 200, (frames, 17, 3)).astype(np.float32), f)


def test_direct_and_staged_data_have_identical_fingerprints(tmp_path):
    subjects = ["001", "002"]
    data = tmp_path / "project" / "CASIA-B_HRNet"
    _write_dataset(data, subjects)
    direct_root, info = stage_nm(tmp_path / "project", tmp_path / "ws", subjects, "direct", data_root=data)
    staged_root, _ = stage_nm(tmp_path / "project", tmp_path / "ws", subjects, "folder")
    assert info["mode"] == "direct" and direct_root == data and staged_root != data
    a = audit_nm(discover_nm(direct_root, subjects))[1]["data_sha256"]
    b = audit_nm(discover_nm(staged_root, subjects))[1]["data_sha256"]
    assert a == b


def test_undeclared_missing_clip_stops(tmp_path):
    _write_dataset(tmp_path, ["001", "002"])
    (tmp_path / "001/nm-05/000/000.pkl").unlink()
    with pytest.raises(FileNotFoundError):
        discover_nm(tmp_path, ["001", "002"])
