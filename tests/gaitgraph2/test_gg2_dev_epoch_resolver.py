"""Automatic final budgets must come only from completed matching dev results."""

import json
from pathlib import Path

import pytest
import yaml

from gaitrec.gaitgraph2.config import load_config
from gaitrec.gaitgraph2.constants import CHECKPOINTS
from gaitrec.gaitgraph2.pipeline import build_base_config
from scripts.gaitgraph2.gg2_resolve_dev_epoch import resolve


@pytest.fixture
def run_files(tmp_path):
    root = Path(__file__).resolve().parents[2]
    dev_path = tmp_path / "dev.yaml"
    final_path = tmp_path / "final.yaml"
    for dest, name, workspace in [
        (dev_path, "dev/gg2_dev200_aug_official", "dev-work"),
        (final_path, "final/gg2_final200_aug_official_selected", "final-work"),
    ]:
        values = yaml.safe_load((root / "configs/gaitgraph2" / f"{name}.yaml").read_text())
        values.update(project_dir=str(tmp_path), workspace=str(tmp_path / workspace))
        dest.write_text(yaml.safe_dump(values))
    cfg = load_config(dev_path)
    variant = cfg.run_root / "alphapose"
    (variant / "results").mkdir(parents=True)
    train_audit, eval_audit = {"clips": 3894, "data_sha256": "train"}, {"data_sha256": "val"}
    coverage = {"missing_clips": []}
    train_cfg = build_base_config(
        cfg,
        [f"{i:03d}" for i in range(1, 60)],
        [f"{i:03d}" for i in range(60, 75)],
        train_audit,
        eval_audit,
        244,
        coverage,
    )
    train_cfg.update(variant="alphapose", pretrained_sha256=CHECKPOINTS["alphapose"][1])
    history = [
        {"epoch": ep, "dev_rank1_percent": (73.0 if ep == 55 else 60.0) if ep % 5 == 0 else None} for ep in range(201)
    ]
    status = {
        "complete": True,
        "mode": "dev",
        "next_epoch": 201,
        "next_step": 0,
        "global_step": 48800,
        "test_used_for_checkpoint_selection": False,
        "best_dev_epoch": 55,
        "best_dev_rank1_percent": 73.0,
        "history": history,
    }
    files = {
        variant / "training_status.json": status,
        variant / "training_config.json": train_cfg,
        cfg.run_root / "train_input_audit_summary.json": train_audit,
        cfg.run_root / "eval_input_audit_summary.json": eval_audit,
        cfg.run_root / "eval_coverage.json": coverage,
        cfg.run_root / "summary.json": [
            {"model": "alphapose", "mode": "dev", "selected_epoch": 55, "selected_nm_rank1_percent": 73.0}
        ],
        variant / "results" / "selected_checkpoint.json": {"epoch": 55, "mode": "dev", "selected_using_test": False},
    }
    for p, value in files.items():
        p.write_text(json.dumps(value))
    return dev_path, final_path, tmp_path / "resolved.yaml", variant, cfg.run_root


def test_resolves_only_budget_and_keeps_full_horizon(run_files):
    dev, final, output, _, _ = run_files
    receipt = resolve(dev, final, output)
    cfg = load_config(output)
    assert cfg.mode == "final" and cfg.epochs == 200 and cfg.final_selected_epoch == 55
    assert receipt["load_dev_weights"] is False
    assert receipt["test_used_for_checkpoint_selection"] is False
    assert len(receipt["source_sha256"]) == 7
    assert (output.parent / "dev_epoch_selection" / "training_config.json").exists()
    before = load_config(final).to_dict()
    after = cfg.to_dict()
    assert [k for k in before if before[k] != after[k]] == ["final_selected_epoch"]


@pytest.mark.parametrize("change", ["incomplete", "budget", "recipe", "history", "test", "epoch0", "summary"])
def test_refuses_inconsistent_or_unfinished_dev(run_files, change):
    dev, final, output, variant, root = run_files
    status_path = variant / "training_status.json"
    status = json.loads(status_path.read_text())
    if change == "incomplete":
        status["complete"] = False
    elif change == "budget":
        status["global_step"] = 48799
    elif change == "history":
        status["best_dev_epoch"] = 60
    elif change == "test":
        status["test_used_for_checkpoint_selection"] = True
    elif change == "epoch0":
        status["history"][0]["dev_rank1_percent"] = 90.0
        status.update(best_dev_epoch=0, best_dev_rank1_percent=90.0)
    elif change == "recipe":
        path = variant / "training_config.json"
        data = json.loads(path.read_text())
        data["spatial_augmentation"]["joint_noise_xy"] = 99
        path.write_text(json.dumps(data))
    elif change == "summary":
        (root / "summary.json").write_text("[]")
    status_path.write_text(json.dumps(status))
    with pytest.raises(ValueError):
        resolve(dev, final, output)
    assert not output.exists()


def test_refuses_final_recipe_drift(run_files):
    dev, final, output, _, _ = run_files
    values = yaml.safe_load(final.read_text())
    values["point_noise_xy"] = 0.5
    final.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="recipes differ"):
        resolve(dev, final, output)


def test_first_epoch_wins_equal_rank1(run_files):
    dev, final, output, variant, _ = run_files
    path = variant / "training_status.json"
    status = json.loads(path.read_text())
    status["history"][100]["dev_rank1_percent"] = 73.0
    path.write_text(json.dumps(status))
    assert resolve(dev, final, output)["selected_epoch"] == 55
