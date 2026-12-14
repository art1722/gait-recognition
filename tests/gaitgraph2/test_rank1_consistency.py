"""The GaitGraph2 NM cross-view Rank-1 equals the GaitGraph-1 evaluator on the same embeddings."""

import numpy as np
import pytest

from gaitrec.gaitgraph1.evaluate import evaluate_casia_b_rank1
from gaitrec.gaitgraph2.evaluate import rank1_nm

VIEWS = [f"{v:03d}" for v in range(0, 181, 18)]
SEQUENCES = [f"nm-{i:02d}" for i in range(1, 7)]
DEV_EVAL = [f"{i:03d}" for i in range(60, 75)]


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
