"""Train version-08 GaitGraph as a package. Run after python -m pip install -e ."""

from __future__ import annotations
import argparse
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--split", choices=["dev", "final"], required=True)
    p.add_argument("--experiment", choices=["mock_2_0", "100_10", "300_100"])
    p.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for this run"
    )
    p.add_argument("--data-root", type=Path)
    p.add_argument("--gaitgraph-repo", type=Path)
    p.add_argument(
        "--run-until-epoch",
        type=int,
        help="Stop at this epoch; keep the full OneCycle horizon",
    )
    p.add_argument(
        "--selected-checkpoint", choices=["best_val_loss", "best_val_rank1", "final"]
    )
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--loss-eval-num-batches", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    import torch
    from gaitrec.gaitgraph1.config import load_config, resolve_runtime
    from gaitrec.gaitgraph1.train import run_experiment

    overrides = {
        name: getattr(args, name)
        for name in (
            "split",
            "experiment",
            "output_dir",
            "data_root",
            "gaitgraph_repo",
            "run_until_epoch",
            "selected_checkpoint",
            "batch_size",
            "num_workers",
            "loss_eval_num_batches",
        )
        if getattr(args, name) is not None
    }
    cfg = load_config(args.config, **overrides)
    device, use_amp = resolve_runtime()
    if args.device != "auto":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device(args.device)
        use_amp = device.type == "cuda"
    if args.no_amp:
        use_amp = False
    result = run_experiment(
        cfg, device=device, use_amp=use_amp, plots=not args.no_plots
    )
    print(
        f"Training finished at epoch {result['completed_epoch']}. Results: {result['rank1_csv']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
