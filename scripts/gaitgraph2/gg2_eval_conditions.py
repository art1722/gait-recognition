"""Evaluate finished GaitGraph2 checkpoints on NM, BG and CL probes (NM-01–04 gallery). No training.

  python scripts/gaitgraph2/gg2_eval_conditions.py --config configs/gaitgraph2/final/gg2_final200_aug_spatial10_allcond_full.yaml
  python scripts/gaitgraph2/gg2_eval_conditions.py --config configs/gaitgraph2/final/gg2_final_official_casia_b_reference.yaml --checkpoints official

Checkpoints: ``selected`` (the run's evaluated checkpoint), ``initial`` (after AdaBN, before fine-tuning),
``pretrained`` (OUMVLP weights, no AdaBN) and ``official`` (released CASIA-B checkpoint, final mode only).
Results go to ``<run_root>/<variant>/results/conditions/`` or ``<run_root>/official_casia_b_frozen/conditions/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VIEWS = [f"{i:03d}" for i in range(0, 181, 18)]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--checkpoints",
        nargs="+",
        choices=["selected", "initial", "pretrained", "official"],
        default=["selected", "initial"],
    )
    p.add_argument("--batch-size", type=int)
    return p


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def embed_all(records, prepare, embed, model, batch_size, load_skeleton):
    import numpy as np
    import torch

    from gaitrec.gaitgraph2.utils import progress

    parts = []
    for start in progress(range(0, len(records), batch_size), desc="embedding"):
        batch = records[start : start + batch_size]
        parts.append(embed(model, torch.stack([prepare(load_skeleton(r["path"])) for r in batch])))
    return np.concatenate(parts, axis=0)


def main(argv=None):
    args = parser().parse_args(argv)
    from gaitrec.gaitgraph2 import utils
    from gaitrec.gaitgraph2.assets import get_official_assets, load_source
    from gaitrec.gaitgraph2.conditions import PROBE_SEQUENCES, discover_condition_records, rank1_by_condition
    from gaitrec.gaitgraph2.config import load_config
    from gaitrec.gaitgraph2.data import load_skeleton, subject_splits
    from gaitrec.gaitgraph2.features import embed_batch, embed_casia_b_batch, prepare_casia_b_clip, prepare_clip
    from gaitrec.gaitgraph2.models import (
        load_official_casia_b_checkpoint,
        load_pretrained,
        load_selected,
        make_random_backbone,
    )
    from gaitrec.gaitgraph2.pipeline import _setup_torch
    from gaitrec.gaitgraph2.utils import atomic_json, sha256_file

    cfg = load_config(args.config)
    cfg.validate()
    if "official" in args.checkpoints and cfg.mode != "final":
        raise SystemExit("The released CASIA-B checkpoint was trained on IDs 001–074; evaluate it in final mode only.")
    utils.PROGRESS_BARS = cfg.progress_bars
    torch, device = _setup_torch(cfg)
    batch_size = args.batch_size or cfg.eval_batch_size
    T = cfg.sequence_length
    _, eval_subjects = subject_splits(cfg.mode)
    if cfg.data_source != "direct":
        raise SystemExit("Condition evaluation reads the dataset in place: use a config with data_source: direct.")
    records, coverage = discover_condition_records(cfg.resolved_data_root, eval_subjects, cfg.known_missing_eval_clips)
    print(f"Evaluation records: {len(records)} clips, {len(eval_subjects)} identities, mode {cfg.mode}")
    for condition in PROBE_SEQUENCES:
        c = coverage[condition]
        print(f"  {condition.upper()} probes: {c['available_probes']}/{c['expected_probes']}")
    source, checkpoint_root = get_official_assets(
        cfg.resolved_assets_dir, cfg.project_dir, cfg.persistent_cache, include_weights=True, allow_download=False
    )
    src = load_source(source)

    jobs = []
    for variant in cfg.model_variants:
        variant_dir = cfg.run_root / variant
        if "selected" in args.checkpoints:
            meta_path = variant_dir / "results" / "selected_checkpoint.json"
            if not meta_path.is_file():
                raise FileNotFoundError(f"No evaluated checkpoint yet: {meta_path}. Finish the run first.")
            meta = json.loads(meta_path.read_text())
            jobs.append(("selected", variant, Path(meta["path"]), meta.get("epoch"), variant_dir / "results"))
        if "initial" in args.checkpoints:
            jobs.append(("initial", variant, variant_dir / "initial.pt", 0, variant_dir / "results"))
        if "pretrained" in args.checkpoints:
            jobs.append(("pretrained", variant, None, None, variant_dir / "results"))
    if "official" in args.checkpoints:
        jobs.append(("official", "official_casia_b", None, None, cfg.run_root / "official_casia_b_frozen"))

    summary_rows = []
    for kind, variant, path, epoch, out_root in jobs:
        out_dir = out_root / "conditions"
        out_dir.mkdir(parents=True, exist_ok=True)
        if kind == "official":
            model, provenance = load_official_casia_b_checkpoint(src, cfg.resolved_assets_dir, device)
            checkpoint_sha = provenance["sha256"]
            embeddings = embed_all(
                records,
                lambda raw: prepare_casia_b_clip(src, raw, T),
                lambda m, x: embed_casia_b_batch(src, m, x, T, tta=cfg.use_tta),
                model,
                batch_size,
                load_skeleton,
            )
        else:
            if kind == "pretrained":
                model, provenance = load_pretrained(src, checkpoint_root, variant, device)
                checkpoint_sha = provenance["sha256"]
            else:
                if not path.is_file():
                    raise FileNotFoundError(path)
                model = make_random_backbone(src, device)
                load_selected(model, path)
                checkpoint_sha = sha256_file(path)
            model.eval()
            embeddings = embed_all(
                records,
                lambda raw: prepare_clip(src, raw, T),
                lambda m, x: embed_batch(src, m, x, T, tta=cfg.use_tta),
                model,
                batch_size,
                load_skeleton,
            )
        label = f"{variant}_{kind}"
        for condition in PROBE_SEQUENCES:
            result = rank1_by_condition(embeddings, records, condition)
            write_csv(
                out_dir / f"{label}_{condition}_rank1_by_view.csv",
                [{"probe_view": v, "rank1_percent": x} for v, x in zip(VIEWS, result["by_probe"])]
                + [{"probe_view": "mean", "rank1_percent": result["mean"]}],
            )
            write_csv(out_dir / f"{label}_{condition}_predictions.csv", result["predictions"])
            write_csv(out_dir / f"{label}_{condition}_pair_counts.csv", result["pair_counts"])
            summary_rows.append(
                {
                    "run_name": cfg.run_name,
                    "mode": cfg.mode,
                    "train_conditions": ",".join(cfg.train_conditions),
                    "model": variant,
                    "checkpoint": kind,
                    "epoch": epoch,
                    "checkpoint_sha256": checkpoint_sha,
                    "condition": condition,
                    "probe_clips": coverage[condition]["available_probes"],
                    "expected_probe_clips": coverage[condition]["expected_probes"],
                    "rank1_percent": result["mean"],
                }
            )
            print(f"{label}: {condition.upper()} Rank-1 = {result['mean']:.2f}%")
        if kind == "selected":
            stored = cfg.run_root / "summary.json"
            if stored.is_file():
                reported = [r for r in json.loads(stored.read_text()) if r["model"] == variant]
                if reported:
                    nm = next(r["rank1_percent"] for r in summary_rows[-3:] if r["condition"] == "nm")
                    diff = nm - reported[-1]["selected_nm_rank1_percent"]
                    print(f"{label}: NM check against summary.json: {diff:+.4f} percentage points")
        atomic_json(
            out_dir / f"{label}_provenance.json",
            {
                "config": str(args.config),
                "run_root": str(cfg.run_root),
                "checkpoint": kind,
                "checkpoint_path": str(path) if path else None,
                "checkpoint_sha256": checkpoint_sha,
                "torch": torch.__version__,
                "device": device,
                "tta": cfg.use_tta,
                "sequence_length": T,
                "coverage": coverage,
            },
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_dir = cfg.run_root / "conditions"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary_dir / "conditions_summary.csv", summary_rows)
    print("Summary:", summary_dir / "conditions_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
