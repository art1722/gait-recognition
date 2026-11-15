"""Evaluate a saved 08_2 checkpoint without training or rewriting checkpoint files.

Run from the project root after `python -m pip install -e .`.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "final"], required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--gaitgraph-repo", type=Path)
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Use a NEW directory, separate from the saved training run",
    )
    p.add_argument("--batch-size", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument(
        "--no-amp",
        action="store_true",
        help="Diagnostic override; may change numerical results",
    )
    p.add_argument("--no-plots", action="store_true")
    p.add_argument(
        "--supcon-loss",
        action="store_true",
        help="Also compute fixed P×K loss on evaluation identities",
    )
    p.add_argument("--baseline-csv", type=Path)
    p.add_argument(
        "--atol-pp",
        type=float,
        default=0.0,
        help="CSV regression tolerance in percentage points; default exact",
    )
    return p


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    args = parser().parse_args(argv)
    # --help works before importing torch or the external source.
    import random
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from gaitrec.gaitgraph1.config import load_config, resolve_runtime, validate_eval_checkpoint
    from gaitrec.gaitgraph1.constants import ALL_SEQUENCES, VIEWS
    from gaitrec.gaitgraph1.external import load_gaitgraph
    from gaitrec.gaitgraph1.transforms import make_eval_transform
    from gaitrec.gaitgraph1.data import (
        build_samples,
        CASIABGaitGraphEvalDataset,
        FixedIdentityBalancedBatchSampler,
    )
    from gaitrec.gaitgraph1.models import (
        build_resgcn,
        build_criterion,
        read_checkpoint,
        validate_checkpoint_config,
    )
    from gaitrec.gaitgraph1.evaluate import (
        collect_eval_embeddings,
        evaluate_casia_b_rank1,
        compute_comparable_supcon_loss,
    )
    from gaitrec.gaitgraph1.report import write_evaluation_report, compare_rank1_csv

    overrides = {
        "split": args.split,
        "eval_only_checkpoint": args.checkpoint,
        "output_dir": args.output_dir,
    }
    for name in ("data_root", "gaitgraph_repo", "batch_size"):
        if getattr(args, name) is not None:
            overrides[name] = getattr(args, name)
    cfg = load_config(args.config, **overrides)
    validate_eval_checkpoint(cfg)
    if not np.isfinite(args.atol_pp) or args.atol_pp < 0:
        raise ValueError("--atol-pp must be finite and nonnegative")
    if args.baseline_csv is not None and not args.baseline_csv.is_file():
        raise FileNotFoundError(args.baseline_csv)
    if cfg.output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {cfg.output_dir}. Choose a new directory."
        )
    device, use_amp = resolve_runtime()
    if args.device != "auto":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device(args.device)
        use_amp = device.type == "cuda"
    if args.no_amp:
        use_amp = False
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    upstream = load_gaitgraph(cfg.gaitgraph_repo)
    graph = upstream.Graph("coco")
    transform = make_eval_transform(cfg, upstream, graph)
    checkpoint = read_checkpoint(args.checkpoint, device=device)
    missing_metadata = validate_checkpoint_config(checkpoint, cfg)
    if missing_metadata:
        print(f"WARNING: checkpoint metadata unavailable for {missing_metadata}")
    model = build_resgcn(cfg, upstream, graph, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    epoch = checkpoint.get("epoch")
    samples, missing = build_samples(
        cfg.data_root, cfg.eval_subjects, ALL_SEQUENCES, VIEWS
    )
    if not samples:
        raise RuntimeError(f"No evaluation files found in {cfg.data_root}")
    dataset = CASIABGaitGraphEvalDataset(samples, transform)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    print(
        f"Evaluating {cfg.eval_label}: {cfg.eval_subjects[0]}–{cfg.eval_subjects[-1]}, "
        f"epoch={epoch}, clips={len(samples)}, device={device}, AMP={use_amp}"
    )
    embeddings, confidence_stats = collect_eval_embeddings(
        loader,
        "Evaluation embeddings",
        model=model,
        device=device,
        use_amp=use_amp,
        use_time_reverse=cfg.use_eval_time_reverse,
        collect_confidence=True,
    )
    if len(embeddings) != len(samples) or not all(
        np.isfinite(v).all() for v in embeddings.values()
    ):
        raise FloatingPointError(
            "Missing, duplicate, or non-finite evaluation embeddings"
        )
    result = evaluate_casia_b_rank1(
        embeddings,
        collect_predictions=True,
        confidence_stats=confidence_stats,
    )
    if not np.isfinite(result["rank1_by_view"]).all():
        raise ValueError(
            "Incomplete view/condition coverage; cannot report a complete CASIA-B table"
        )
    loss = None
    if args.supcon_loss:
        sampler = FixedIdentityBalancedBatchSampler(
            samples,
            cfg.loss_eval_identities_per_batch,
            cfg.loss_eval_samples_per_identity,
            cfg.loss_eval_num_batches,
            cfg.loss_eval_seed + 1,
        )
        loss_loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
        )
        loss = compute_comparable_supcon_loss(
            loss_loader,
            "Evaluation SupCon",
            model=model,
            criterion=build_criterion(cfg, upstream, device),
            device=device,
            use_amp=use_amp,
        )
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(cfg.gaitgraph_repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
    metadata = {
        "operation": "evaluate_only",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "config": settings,
        "train_subjects_expected": list(cfg.train_subjects),
        "eval_subjects": list(cfg.eval_subjects),
        "missing_checkpoint_metadata": missing_metadata,
        "found_clips": len(samples),
        "missing_clips": [str(p) for p in missing],
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "python_version": sys.version,
        "device": str(device),
        "use_amp": use_amp,
        "upstream_git_commit": revision,
        "eval_supcon_loss": loss,
        "same_view_excluded": True,
    }
    cfg.output_dir.mkdir(parents=True, exist_ok=False)
    csv_path = write_evaluation_report(
        result, cfg, epoch=epoch, metadata=metadata, plots=not args.no_plots
    )
    for probe, score in zip(result["probe_names"], result["rank1_means"] * 100):
        print(f"{probe}: {score:.2f}%")
    print(f"Macro: {result['rank1_macro_mean'] * 100:.2f}%\nSaved: {csv_path}")
    if args.baseline_csv is not None:
        comparison = compare_rank1_csv(
            csv_path, args.baseline_csv, atol_pp=args.atol_pp
        )
        comparison["baseline_csv"] = str(args.baseline_csv.resolve())
        comparison["baseline_sha256"] = file_sha256(args.baseline_csv)
        with (cfg.output_dir / "regression_comparison.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(comparison, file, indent=2, allow_nan=False)
        print(
            "Regression:",
            "PASS" if comparison["passed"] else "FAIL",
            f"({comparison['compared_cells']} cells, max difference "
            f"{comparison['max_abs_difference_percentage_points']:.6f} pp)",
        )
        return 0 if comparison["passed"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
