"""All-condition A0/A1 runs, A2 seed repeats and the released-checkpoint reference: declared changes only."""

from dataclasses import asdict
from pathlib import Path

import pytest

from gaitrec.gaitgraph2.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/gaitgraph2"
SLURM = ROOT / "slurm/gaitgraph2"
LOCATION_FIELDS = {"run_name", "workspace"}
A0 = dict(joint_noise_xy=0.0, point_noise_xy=0.0, point_noise_confidence=0.0, random_move=[0.0, 0.0])
A1 = dict(joint_noise_xy=0.1, point_noise_xy=0.05, point_noise_confidence=0.05, random_move=[3, 1])
DEV = {
    "gg2_dev200_baseline_allcond": A0,
    "gg2_dev200_aug_official_allcond": A1,
}
FINALS = {
    "gg2_final200_baseline_allcond_full": A0,
    "gg2_final200_aug_official_allcond_full": A1,
    "gg2_final200_aug_spatial10_allcond_seed1_full": dict(seed=1),
    "gg2_final200_aug_spatial10_allcond_seed2_full": dict(seed=2),
}
REFERENCE_RUN = "gg2_final_official_casia_b_reference"
NEW = {**DEV, **FINALS}


def config_path(stem):
    (path,) = CONFIGS.rglob(f"{stem}.yaml")
    return path


def wrapper_path(stem):
    (path,) = SLURM.rglob(f"{stem}.sh")
    return path


def rel(path):
    return path.relative_to(ROOT).as_posix()


def values(stem):
    return asdict(load_config(config_path(stem)))


def check_changes(reference, stem, changes):
    ref, cfg = values(reference), values(stem)
    assert {k for k in cfg if cfg[k] != ref[k]} - LOCATION_FIELDS == {k for k, v in changes.items() if ref[k] != v}
    assert all(cfg[k] == v for k, v in changes.items())
    assert cfg["train_conditions"] == ["nm", "bg", "cl"]
    return cfg


@pytest.mark.parametrize("stem,changes", DEV.items())
def test_dev_config_changes_only_declared_fields(stem, changes):
    cfg = check_changes("gg2_dev200_aug_spatial10_allcond", stem, changes)
    assert (cfg["mode"], cfg["epochs"], cfg["final_selected_epoch"]) == ("dev", 200, None)


@pytest.mark.parametrize("stem,changes", FINALS.items())
def test_final_config_changes_only_declared_fields(stem, changes):
    cfg = check_changes("gg2_final200_aug_spatial10_allcond_full", stem, changes)
    assert (cfg["mode"], cfg["epochs"], cfg["final_selected_epoch"]) == ("final", 200, None)


def test_reference_run_is_evaluation_only():
    cfg = load_config(config_path(REFERENCE_RUN))
    assert (cfg.mode, cfg.stage, cfg.run_official_casia_b) == ("final", "frozen", True)
    assert not cfg.do_train


def test_run_names_and_workspaces_are_new():
    stems = [*NEW, REFERENCE_RUN]
    existing = [load_config(p) for p in sorted(CONFIGS.rglob("gg2_*.yaml")) if p.stem not in stems]
    new = [load_config(config_path(stem)) for stem in stems]
    assert len({(c.run_name, c.mode) for c in new}) == len(new)
    assert not {(c.run_name, c.mode) for c in new} & {(c.run_name, c.mode) for c in existing}
    assert len({c.workspace for c in new}) == len(new)
    assert not {c.workspace for c in new} & {c.workspace for c in existing}


@pytest.mark.parametrize("stem", [*NEW, REFERENCE_RUN])
def test_wrapper_runs_its_own_config(stem):
    text = wrapper_path(stem).read_text()
    assert f"slurm/gaitgraph2/run_gg2_snapshot.sh {rel(config_path(stem))} {rel(wrapper_path(stem))}\n" in text
    assert text.count("--job-name") == 1
