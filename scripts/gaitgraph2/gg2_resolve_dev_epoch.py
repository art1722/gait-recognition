"""Resolve a final stopping epoch from completed, matching dev JSON; never read test results."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gaitrec.gaitgraph2.config import load_config
from gaitrec.gaitgraph2.constants import CHECKPOINTS
from gaitrec.gaitgraph2.pipeline import build_base_config


def resolve(dev_path, final_path, output):
    dev = load_config(dev_path)
    final = load_config(final_path)
    if (dev.mode != "dev" or final.mode != "final" or dev.stage != "train"
            or final.stage != "train" or dev.epochs != 200 or final.epochs != 200
            or dev.model_variants != ["alphapose"] or final.final_selected_epoch is not None
            or dev.final_selected_epoch is not None):
        raise ValueError("Expected matching dev/final 200-epoch training templates, alphapose only")
    ignored = {"mode", "run_name", "workspace", "final_selected_epoch"}
    differences = [k for k, v in dev.to_dict().items()
                   if k not in ignored and v != final.to_dict()[k]]
    if differences:
        raise ValueError(f"Dev/final recipes differ: {differences}")
    if dev.run_root == final.run_root or dev.workspace == final.workspace:
        raise ValueError("Dev and final require separate run and workspace folders")

    root = dev.run_root
    variant = root / "alphapose"
    files = {"status": variant / "training_status.json",
             "training_config": variant / "training_config.json",
             "summary": root / "summary.json",
             "train_audit": root / "train_input_audit_summary.json",
             "eval_audit": root / "eval_input_audit_summary.json",
             "coverage": root / "eval_coverage.json",
             "selected_checkpoint": variant / "results" / "selected_checkpoint.json"}
    records = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in files.items()}
    status = records["status"]
    if (status.get("complete") is not True or status.get("mode") != "dev"
            or status.get("next_epoch") != 201 or status.get("next_step") != 0
            or status.get("test_used_for_checkpoint_selection") is not False):
        raise ValueError("Matching dev training must be complete, with no test-based selection")
    train_ids = [f"{i:03d}" for i in range(1, 60)]
    val_ids = [f"{i:03d}" for i in range(60, 75)]
    steps = dev.steps_per_epoch or math.ceil(
        records["train_audit"]["clips"] / (dev.identities_per_batch * dev.clips_per_id))
    expected = build_base_config(dev, train_ids, val_ids, records["train_audit"],
                                 records["eval_audit"], steps, records["coverage"])
    expected.update(variant="alphapose", pretrained_sha256=CHECKPOINTS["alphapose"][1])
    if records["training_config"] != expected or status.get("global_step") != 200 * steps:
        raise ValueError("Saved dev training recipe/budget does not match the declared dev YAML")
    history = status.get("history", [])
    if [h.get("epoch") for h in history] != list(range(201)):
        raise ValueError("Expected complete dev epoch history 0..200")
    evaluated = [(h["epoch"], h["dev_rank1_percent"]) for h in history
                 if h.get("dev_rank1_percent") is not None]
    if not evaluated or any(not isinstance(s, (int, float)) or not math.isfinite(s)
                            or not 0 <= s <= 100 for _, s in evaluated):
        raise ValueError("Invalid development Rank-1 history")
    epoch, score = max(evaluated, key=lambda item: item[1])  # First epoch wins ties, as in fit_nm.
    if status.get("best_dev_epoch") != epoch or not math.isclose(
            status.get("best_dev_rank1_percent", -1), score, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Dev best epoch/score disagree with the recorded Rank-1 history")
    if epoch == 0:
        raise ValueError("Dev selected epoch 0 (AdaBN only). V4 cannot express this as a final training stop; review separately.")
    summary = [r for r in records["summary"] if r.get("model") == "alphapose"
               and r.get("mode") == "dev"]
    selected = records["selected_checkpoint"]
    if (len(summary) != 1 or summary[0].get("selected_epoch") != epoch
            or not math.isclose(summary[0].get("selected_nm_rank1_percent", -1), score,
                                rel_tol=0, abs_tol=1e-6)
            or selected.get("epoch") != epoch or selected.get("mode") != "dev"
            or selected.get("selected_using_test") is not False):
        raise ValueError("Completed dev evaluation disagrees with the selected epoch")

    output = Path(output)
    receipt = output.parent / "dev_epoch_selection"
    receipt.mkdir(exist_ok=False)
    hashes = {}
    for key, path in files.items():
        shutil.copyfile(path, receipt / f"{key}.json")
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    protocol = {"dev_run_root": str(root), "selected_epoch": epoch,
                "dev_rank1_percent": score, "cosine_horizon": 200,
                "selection": "maximum dev NM Rank-1, earliest epoch wins exact ties",
                "test_used_for_checkpoint_selection": False,
                "load_dev_weights": False, "source_sha256": hashes}
    (receipt / "selection.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    values = final.to_dict()
    values["final_selected_epoch"] = epoch
    load_config(overrides=values)  # Validate before emitting the job-specific YAML.
    output.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    print(json.dumps(protocol, indent=2))
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-config", type=Path, required=True)
    parser.add_argument("--final-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    resolve(args.dev_config, args.final_config, args.output)
