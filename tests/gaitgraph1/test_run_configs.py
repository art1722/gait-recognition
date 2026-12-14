"""Committed GaitGraph-1 run configs differ from the 300 + 100 preset only in split, selection, batch and seed."""

from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from gaitrec.gaitgraph1.config import load_config

ROOT = Path(__file__).resolve().parents[2]
PRESET = ROOT / "configs/gaitgraph1/gaitgraph_300_100.yaml"
RUNS = {
    "dev/gg1_dev_300_100_b128": dict(split="dev", batch_size=128, seed=0),
    "dev/gg1_dev_300_100_b32": dict(split="dev", batch_size=32, seed=0),
    "final/gg1_final_300_100_b128": dict(split="final", batch_size=128, seed=0),
    "final/gg1_final_300_100_b32": dict(split="final", batch_size=32, seed=0),
    "final/gg1_final_300_100_b32_seed1": dict(split="final", batch_size=32, seed=1),
    "final/gg1_final_300_100_b32_seed2": dict(split="final", batch_size=32, seed=2),
}


def load(path, split):
    return asdict(load_config(path, environ={}, split=split, output_dir="/tmp/gg1-config-test"))


@pytest.mark.parametrize("stem,changes", RUNS.items())
def test_run_config_changes_only_declared_fields(stem, changes):
    path = ROOT / "configs/gaitgraph1" / f"{stem}.yaml"
    assert yaml.safe_load(path.read_text())["split"] == changes["split"]
    preset, cfg = load(PRESET, changes["split"]), load(path, changes["split"])
    changed = {k for k in cfg if cfg[k] != preset[k]}
    assert changed <= {"batch_size", "seed", "loss_eval_num_batches"}
    assert all(cfg[k] == v for k, v in changes.items())
    assert cfg["experiment"] == "300_100" and cfg["loss_eval_num_batches"] == 16
    assert cfg["selected_checkpoint"] == ("final" if changes["split"] == "final" else "best_val_rank1")


@pytest.mark.parametrize("stem", RUNS)
def test_wrapper_runs_its_own_config(stem):
    text = (ROOT / "slurm/gaitgraph1" / f"{stem}.sh").read_text()
    assert f"slurm/gaitgraph1/run_gg1_snapshot.sh configs/gaitgraph1/{stem}.yaml slurm/gaitgraph1/{stem}.sh\n" in text
    assert text.count("--job-name") == 1
