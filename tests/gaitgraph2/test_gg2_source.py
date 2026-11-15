"""Checks that need the official GaitGraph2 v0.1 source and weights.

Skipped unless assets exist: set GG2_ASSETS_DIR, or stage them at external/gaitgraph2_v0.1
with `python scripts/gaitgraph2/fetch_gg2_assets.py --assets-dir external/gaitgraph2_v0.1`.
"""

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("GG2_ASSETS_DIR", ROOT / "external/gaitgraph2_v0.1"))
pytestmark = pytest.mark.skipif(not (ASSETS / "model_weights.zip").is_file(),
                                reason=f"official assets not staged in {ASSETS}")


@pytest.fixture(scope="module")
def src_and_ckpt():
    from gaitrec.gaitgraph2.assets import get_official_assets, load_source
    source, ckpt = get_official_assets(ASSETS, allow_download=False)
    return load_source(source), ckpt


def test_release_input_checks(src_and_ckpt):
    from gaitrec.gaitgraph2.features import run_input_checks
    assert run_input_checks(src_and_ckpt[0], 60)


def test_pretrained_loads_strictly_and_scope_counts(src_and_ckpt):
    from gaitrec.gaitgraph2.models import load_pretrained
    from gaitrec.gaitgraph2.train import configure_trainable, trainable_manifest
    src, ckpt = src_and_ckpt
    model, prov = load_pretrained(src, ckpt, "alphapose", "cpu")
    # File name says epoch=709; Lightning stores the completed-epoch counter (710) inside.
    assert prov["state_tensors"] == 631 and prov["stored_epoch"] == 710
    configure_trainable(model, "last_blocks", 2)
    manifest = trainable_manifest(model, "last_blocks", 2)
    assert manifest["trainable_main_stream_indices"] == [4, 5]
    assert manifest["trainable_parameter_count"] == 269_728          # value printed by the V3 runs


def test_adabn_recomputes_input_statistics(src_and_ckpt, tmp_path):
    import pickle
    from gaitrec.gaitgraph2.adabn import adabn
    from gaitrec.gaitgraph2.models import load_pretrained
    src, ckpt = src_and_ckpt
    model, _ = load_pretrained(src, ckpt, "alphapose", "cpu")
    before = model.input_branches[0].bn.running_mean[:2].clone()
    rng = np.random.default_rng(0)
    records = []
    for i in range(4):
        p = tmp_path / f"{i}.pkl"
        with p.open("wb") as f:
            pickle.dump(np.concatenate([rng.normal([168, 102], [70, 40], (70, 17, 2)),
                                        rng.uniform(.5, 1, (70, 17, 1))], -1).astype(np.float32), f)
        records.append({"path": str(p)})
    info = adabn(src, model, records, 60, "all", batch_size=2)
    after = model.input_branches[0].bn.running_mean[:2]
    assert info["layers"] > 3 and not torch.allclose(before, after)
    assert abs(float(after[0]) - 168) < 40                              # OUMVLP stats were ≈679 px
    assert all(m.momentum is not None for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
