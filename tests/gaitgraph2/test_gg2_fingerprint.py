"""The training fingerprint must stay byte-identical to the V3 notebook, or V4 cannot resume V3 runs."""

import json

from gaitrec.gaitgraph2.config import GG2Config
from gaitrec.gaitgraph2.data import subject_splits
from gaitrec.gaitgraph2.pipeline import build_base_config

COVERAGE = {"missing_clips": ["094/nm-01/000/000.pkl"], "policy": "p"}
AUDIT_T, AUDIT_E = {"data_sha256": "train-sha"}, {"data_sha256": "eval-sha"}

# Keys and values written out exactly as in V3 notebook cell 13 (dev, nm_adabn60_v1).
EXPECTED_DEV = {
    "pipeline_version": "gg2-coco17-midpointneck-releasefeatures-matched60-v2",
    "mode": "dev",
    "train_subjects": [f"{i:03d}" for i in range(1, 60)],
    "eval_subjects": [f"{i:03d}" for i in range(60, 75)],
    "train_data_sha256": "train-sha",
    "eval_data_sha256": "eval-sha",
    "initialization": "oumvlp",
    "trainable_scope": "last_blocks",
    "epochs": 60,
    "steps_per_epoch": 244,
    "learning_rate": 1e-4,
    "min_learning_rate": 1e-6,
    "weight_decay": 0.0,
    "optimizer": "Adam",
    "scheduler": "CosineAnnealingLR_epoch",
    "temperature": 0.01,
    "loss": "SupCon_normalized_Euclidean_AvgNonZero",
    "identities_per_batch": 8,
    "clips_per_id": 2,
    "augmented_views": 2,
    "flip_time": 0.5,
    "flip_lr": 0.5,
    "gradient_clip_norm": 5.0,
    "seed": 0,
    "eval_every_epochs": 5,
    "eval_batch_size": 16,
    "tta": True,
    "checkpoint_every_steps": 50,
    "precision": "float32",
    "tf32": False,
    "source_sha256": "5be1550d835b10047c4f1a8ed56b0a26c0a2dae60e6cfcd7110bb2d109376224",
    "source_tag": "v0.1",
    "backend": "resgcn-n51-r4",
    "sequence_length": 60,
    "num_joints": 18,
    "num_input": 3,
    "num_channel": 5,
    "embedding_size": 128,
    "gallery": ["nm-01", "nm-02", "nm-03", "nm-04"],
    "probe": ["nm-05", "nm-06"],
    "identical_view_excluded": True,
    "last_backbone_blocks": 2,
    "adabn_scope": "all",
    "eval_missing_clips": ["094/nm-01/000/000.pkl"],
    "evaluation_coverage_policy": "p",
}


def _build(cfg):
    t, e = subject_splits(cfg.mode)
    return build_base_config(cfg, t, e, AUDIT_T, AUDIT_E, 244, COVERAGE)


def test_dev_base_config_matches_v3():
    got = _build(GG2Config())
    assert json.dumps(got, sort_keys=True) == json.dumps(EXPECTED_DEV, sort_keys=True)


def test_optional_keys_only_when_used():
    no_adabn = _build(GG2Config(adabn_scope=None))
    assert "adabn_scope" not in no_adabn  # old V3 runs keep their fingerprints
    dev_with_epoch = _build(GG2Config(final_selected_epoch=55))
    assert "final_selected_epoch" not in dev_with_epoch
    final = _build(GG2Config(mode="final", final_selected_epoch=55))
    assert final["final_selected_epoch"] == 55 and final["train_subjects"][-1] == "074"
