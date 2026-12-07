"""Measure model size, compute and inference speed for one approach on real CASIA-B clips.

Run once per approach, each in its own process (the two official sources both define ``models``):

  python scripts/benchmark_models.py --approach gaitgraph1 --checkpoint <gaitgraph_final.pth> \
      --gg1-config configs/gaitgraph1/gaitgraph_300_100.yaml --gaitgraph-repo external/GaitGraph \
      --data-root <CASIA-B_HRNet> --output results/benchmark/gaitgraph1.json
  python scripts/benchmark_models.py --approach gaitgraph2 --checkpoint <run>/alphapose/last.pt \
      --assets-dir external/gaitgraph2_v0.1 --data-root <CASIA-B_HRNet> --output results/benchmark/gaitgraph2.json

Timings cover the full embedding path (preparation, network, test-time augmentation), not the gallery search.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VIEWS = [f"{i:03d}" for i in range(0, 181, 18)]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--approach", choices=["gaitgraph1", "gaitgraph2"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--gg1-config", type=Path, default=ROOT / "configs/gaitgraph1/gaitgraph_300_100.yaml")
    p.add_argument("--gaitgraph-repo", type=Path, default=ROOT / "external/GaitGraph")
    p.add_argument("--assets-dir", type=Path, default=ROOT / "external/gaitgraph2_v0.1")
    p.add_argument("--no-tta", action="store_true", help="GaitGraph2 only: one forward pass instead of three")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    return p


def load_clips(data_root, count):
    import pickle

    import numpy as np

    paths = [
        Path(data_root) / s / q / v / f"{v}.pkl"
        for s in ("075", "076", "077")
        for q in ("nm-05", "nm-06")
        for v in VIEWS
    ]
    clips = []
    for path in paths:
        with path.open("rb") as stream:
            clips.append(np.asarray(pickle.load(stream), dtype=np.float32)[:, :, :3])
    return [clips[i % len(clips)] for i in range(count)], [len(c) for c in clips]


def timed(fn, sync, repeats, warmup):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
    return times


def forward_flops(model, example):
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with torch.inference_mode(), counter:
        model(example)
    return counter.get_total_flops()


def main(argv=None):
    args = parser().parse_args(argv)
    import torch

    from gaitrec.api.backends import BACKENDS

    if args.approach == "gaitgraph1":
        spec = {
            "config": str(args.gg1_config),
            "split": "final",
            "gaitgraph_repo": str(args.gaitgraph_repo),
            "checkpoint": str(args.checkpoint),
        }
    else:
        spec = {
            "assets_dir": str(args.assets_dir),
            "sequence_length": 60,
            "tta": not args.no_tta,
            "checkpoint": str(args.checkpoint),
        }
    backend = BACKENDS[args.approach](spec, args.device)
    device = backend.device
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    clips, lengths = load_clips(args.data_root, args.batch_size)
    single = clips[:1]
    backend.embed(single)

    def peak_memory(batch):
        if not cuda:
            return None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        backend.embed(batch)
        sync()
        return torch.cuda.max_memory_allocated(device) / 2**20

    latency = timed(lambda: backend.embed(single), sync, args.repeats, args.warmup)
    batch_times = timed(lambda: backend.embed(clips), sync, max(5, args.repeats // 5), 2)
    model = backend.model
    params = sum(p.numel() for p in model.parameters())
    if args.approach == "gaitgraph1":
        example = torch.stack([backend.transform(single[0])]).to(device)
        passes = 2 if backend.cfg.use_eval_time_reverse else 1
    else:
        from gaitrec.gaitgraph2.features import prepare_clip

        example = torch.stack([prepare_clip(backend.src, single[0], 60)]).to(device)
        passes = 3 if spec["tta"] else 1
    try:
        flops = forward_flops(model, example)
    except Exception as error:
        flops = None
        print("FLOP count unavailable:", error)
    result = {
        "approach": args.approach,
        "network": backend.info["network"],
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": backend.info["checkpoint_sha256"],
        "checkpoint_megabytes": args.checkpoint.stat().st_size / 2**20,
        "parameters": params,
        "embedding_dim": backend.info["embedding_dim"],
        "test_time_augmentation": backend.info["test_time_augmentation"],
        "forward_passes_per_clip": passes,
        "gflops_per_forward_pass": flops / 1e9 if flops is not None else None,
        "gflops_per_clip": flops * passes / 1e9 if flops is not None else None,
        "latency_ms_batch1_median": statistics.median(latency) * 1000,
        "latency_ms_batch1_p90": sorted(latency)[int(0.9 * (len(latency) - 1))] * 1000,
        "throughput_clips_per_s": args.batch_size / statistics.median(batch_times),
        "batch_size": args.batch_size,
        "peak_gpu_memory_mb_batch1": peak_memory(single),
        "peak_gpu_memory_mb_batch": peak_memory(clips),
        "clip_frames_min_median_max": [min(lengths), statistics.median(lengths), max(lengths)],
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "amp": getattr(backend, "use_amp", False),
        "repeats": args.repeats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
