"""Dev-200 augmentation sweep: each committed config differs from A2 only in its declared fields."""

from dataclasses import asdict
from pathlib import Path

import pytest

from gaitrec.gg2.config import load_config, spatial_augmentation_config

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "gg2_dev200_aug_spatial10"
LOCATION_FIELDS = {"run_name", "workspace"}
SWEEP = {
    "gg2_dev200_aug_joint10": dict(joint_noise_xy=1.0, point_noise_xy=0.05),
    "gg2_dev200_aug_point10": dict(joint_noise_xy=0.1, point_noise_xy=0.5),
    "gg2_dev200_aug_spatial30": dict(joint_noise_xy=3.0, point_noise_xy=1.5),
    "gg2_dev200_aug_spatial100": dict(joint_noise_xy=10.0, point_noise_xy=5.0),
    "gg2_dev200_aug_spatial10_nomove": dict(random_move=[0.0, 0.0]),
    "gg2_dev200_aug_spatial10_seed1": dict(seed=1),
    "gg2_dev200_baseline_seed1": dict(seed=1, joint_noise_xy=0.0, point_noise_xy=0.0,
                                      point_noise_confidence=0.0, random_move=[0.0, 0.0]),
}


def values(stem):
    return asdict(load_config(ROOT / "configs" / f"{stem}.yaml"))


@pytest.mark.parametrize("stem,changes", SWEEP.items())
def test_config_changes_only_declared_fields(stem, changes):
    reference, cfg = values(REFERENCE), values(stem)
    changed = {k for k in cfg if cfg[k] != reference[k]} - LOCATION_FIELDS
    assert changed == {k for k, v in changes.items() if reference[k] != v}
    assert all(cfg[k] == v for k, v in changes.items())
    assert (cfg["mode"], cfg["epochs"], cfg["final_selected_epoch"]) == ("dev", 200, None)
    assert cfg["loss_diagnostic_seed"] == reference["loss_diagnostic_seed"]


def test_run_names_and_workspaces_are_new():
    existing = [load_config(p) for p in sorted((ROOT / "configs").glob("gg2_*.yaml"))
                if p.stem not in SWEEP]
    taken = {(c.run_name, c.mode) for c in existing}
    spaces = {c.workspace for c in existing}
    new = [load_config(ROOT / "configs" / f"{stem}.yaml") for stem in SWEEP]
    assert len({(c.run_name, c.mode) for c in new}) == len(new)
    assert not {(c.run_name, c.mode) for c in new} & taken
    assert len({c.workspace for c in new}) == len(new)
    assert not {c.workspace for c in new} & spaces


def test_baseline_seed1_bypasses_spatial_augmentation():
    assert spatial_augmentation_config(load_config(ROOT / "configs/gg2_dev200_baseline_seed1.yaml")) is None


def test_training_fingerprints_are_distinct():
    pytest.importorskip("torch")
    from gaitrec.gg2.pipeline import build_base_config
    from gaitrec.gg2.train import training_fingerprint

    def fingerprint(stem):
        cfg = load_config(ROOT / "configs" / f"{stem}.yaml")
        return training_fingerprint(build_base_config(cfg, ["001", "002"], ["060", "061"],
                                                      {"data_sha256": "t"}, {"data_sha256": "v"}, 244,
                                                      {"missing_clips": []}))

    prints = {stem: fingerprint(stem) for stem in [REFERENCE, *SWEEP]}
    assert len(set(prints.values())) == len(prints)


@pytest.mark.parametrize("stem", SWEEP)
def test_wrapper_runs_its_own_config(stem):
    text = (ROOT / "slurm" / f"{stem}.sh").read_text()
    assert f"slurm/run_gg2_snapshot.sh configs/{stem}.yaml slurm/{stem}.sh\n" in text
    assert "#SBATCH --job-name=gg2-a200-" in text and text.count("--job-name") == 1


def test_submit_helper_and_check_cover_the_sweep():
    submit = (ROOT / "slurm/submit_gg2_aug_sweep.sh").read_text()
    check = (ROOT / "slurm/gg2_aug_sweep_check.sh").read_text()
    variants = submit.split("for variant in ", 1)[1].split(";", 1)[0].split()
    assert sorted(f"gg2_dev200_{v}" for v in variants) == sorted(SWEEP)
    assert all(f"configs/{stem}.yaml" in check for stem in SWEEP)
    assert "configs/gg2_aug_sweep_smoke.yaml" in check
