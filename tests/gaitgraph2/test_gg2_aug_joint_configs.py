"""Joint-noise sweep, seed repeats and full-200 finals: each config differs from A2 only in its declared fields."""

from dataclasses import asdict
from pathlib import Path

import pytest

from gaitrec.gaitgraph2.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/gaitgraph2"
SLURM = ROOT / "slurm/gaitgraph2"


def config_path(stem):
    (path,) = CONFIGS.rglob(f"{stem}.yaml")
    return path


def wrapper_path(stem):
    (path,) = SLURM.rglob(f"{stem}.sh")
    return path


def rel(path):
    return path.relative_to(ROOT).as_posix()


REFERENCE = "gg2_dev200_aug_spatial10"
FINAL_REFERENCE = "gg2_final200_aug_spatial10_full"
LOCATION_FIELDS = {"run_name", "workspace"}
SWEEP = {
    "gg2_dev200_aug_joint3": dict(joint_noise_xy=0.3, point_noise_xy=0.05),
    "gg2_dev200_aug_joint5": dict(joint_noise_xy=0.5, point_noise_xy=0.05),
    "gg2_dev200_aug_joint20": dict(joint_noise_xy=2.0, point_noise_xy=0.05),
    "gg2_dev200_aug_joint30": dict(joint_noise_xy=3.0, point_noise_xy=0.05),
    "gg2_dev200_aug_spatial10_seed2": dict(seed=2),
}
FINALS = {
    "gg2_final200_aug_joint5_full": dict(joint_noise_xy=0.5, point_noise_xy=0.05),
    "gg2_final200_aug_joint10_full": dict(point_noise_xy=0.05),
    "gg2_final200_aug_joint20_full": dict(joint_noise_xy=2.0, point_noise_xy=0.05),
    "gg2_final200_aug_spatial10_seed1_full": dict(seed=1),
    "gg2_final200_aug_spatial10_seed2_full": dict(seed=2),
}
NEW = {**SWEEP, **FINALS}


def values(stem):
    return asdict(load_config(config_path(stem)))


def check_changes(reference, stem, changes):
    ref, cfg = values(reference), values(stem)
    assert {k for k in cfg if cfg[k] != ref[k]} - LOCATION_FIELDS == {k for k, v in changes.items() if ref[k] != v}
    assert all(cfg[k] == v for k, v in changes.items())
    assert cfg["loss_diagnostic_seed"] == ref["loss_diagnostic_seed"]
    return cfg


@pytest.mark.parametrize("stem,changes", SWEEP.items())
def test_dev_config_changes_only_declared_fields(stem, changes):
    cfg = check_changes(REFERENCE, stem, changes)
    assert (cfg["mode"], cfg["epochs"], cfg["final_selected_epoch"]) == ("dev", 200, None)


@pytest.mark.parametrize("stem,changes", FINALS.items())
def test_final_config_changes_only_declared_fields(stem, changes):
    cfg = check_changes(FINAL_REFERENCE, stem, changes)
    assert (cfg["mode"], cfg["epochs"], cfg["final_selected_epoch"]) == ("final", 200, None)


def test_run_names_and_workspaces_are_new():
    existing = [load_config(p) for p in sorted(CONFIGS.rglob("gg2_*.yaml")) if p.stem not in NEW]
    taken = {(c.run_name, c.mode) for c in existing}
    spaces = {c.workspace for c in existing}
    new = [load_config(config_path(stem)) for stem in NEW]
    assert len({(c.run_name, c.mode) for c in new}) == len(new)
    assert not {(c.run_name, c.mode) for c in new} & taken
    assert len({c.workspace for c in new}) == len(new)
    assert not {c.workspace for c in new} & spaces


def test_training_fingerprints_are_distinct():
    pytest.importorskip("torch")
    from gaitrec.gaitgraph2.pipeline import build_base_config
    from gaitrec.gaitgraph2.train import training_fingerprint

    def fingerprint(stem):
        cfg = load_config(config_path(stem))
        return training_fingerprint(
            build_base_config(
                cfg,
                ["001", "002"],
                ["060", "061"],
                {"data_sha256": "t"},
                {"data_sha256": "v"},
                244,
                {"missing_clips": []},
            )
        )

    prints = {stem: fingerprint(stem) for stem in [REFERENCE, FINAL_REFERENCE, *NEW]}
    assert len(set(prints.values())) == len(prints)


@pytest.mark.parametrize("stem", NEW)
def test_wrapper_runs_its_own_config(stem):
    text = wrapper_path(stem).read_text()
    assert f"slurm/gaitgraph2/run_gg2_snapshot.sh {rel(config_path(stem))} {rel(wrapper_path(stem))}\n" in text
    assert "#SBATCH --job-name=gg2-a200-" in text and text.count("--job-name") == 1


def test_submit_helper_and_check_cover_every_new_config():
    submit = (ROOT / "slurm/gaitgraph2/submit_gg2_aug_joint.sh").read_text()
    check = (ROOT / "slurm/gaitgraph2/checks/gg2_aug_joint_check.sh").read_text()
    loops = [part.split(";", 1)[0].split() for part in submit.split("for variant in ")[1:]]
    assert sorted(f"gg2_dev200_{v}" for v in loops[0]) == sorted(SWEEP)
    assert sorted(f"gg2_final200_{v}_full" for v in loops[1]) == sorted(FINALS)
    assert all(rel(config_path(stem)) in check for stem in NEW)
    assert "configs/gaitgraph2/smoke/gg2_aug_joint_smoke.yaml" in check
