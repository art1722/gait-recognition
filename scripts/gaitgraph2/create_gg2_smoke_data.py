"""Create a SYNTHETIC CASIA-B NM layout for GaitGraph2 plumbing checks (never benchmark scores).

  python scripts/gaitgraph2/create_gg2_smoke_data.py --output-dir /tmp/gg2_smoke/CASIA-B_HRNet

Writes {subject}/nm-0X/{view}/{view}.pkl arrays shaped (T,17,3) for subjects 001–124,
with HRNet-like pixel coordinates. Identity offsets make retrieval non-trivial but easy.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def make(output_dir: Path, subjects=range(1, 125), seed=123, min_frames=40, max_frames=90):
    output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    count = 0
    for subject in subjects:
        body = rng.normal(0, 12, size=(1, 17, 2)) + np.array([168.0, 102.0])
        for s in range(1, 7):
            for view in range(0, 181, 18):
                length = int(rng.integers(min_frames, max_frames + 1))
                t = np.arange(length)[:, None, None]
                swing = 6 * np.sin(2 * np.pi * t / 25 + rng.uniform(0, 6.28)) * rng.uniform(0.5, 1.5, (1, 17, 1))
                xy = (
                    body
                    + swing
                    + rng.normal(0, 1.5, size=(length, 17, 2))
                    + np.array([3.0 * t[..., 0], 0 * t[..., 0]]).transpose(1, 2, 0)
                )
                skeleton = np.empty((length, 17, 3), dtype=np.float32)
                skeleton[:, :, :2] = xy
                skeleton[:, :, 2] = rng.uniform(0.6, 1.0, size=(length, 17))
                path = output_dir / f"{subject:03d}" / f"nm-{s:02d}" / f"{view:03d}" / f"{view:03d}.pkl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as stream:
                    pickle.dump(skeleton, stream)
                count += 1
    (output_dir.parent / "_SYNTHETIC.json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "seed": seed,
                "files": count,
                "purpose": "GaitGraph2 plumbing checks only; not research results",
            },
            indent=2,
        )
    )
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-subject", type=int, default=124)
    args = p.parse_args(argv)
    n = make(args.output_dir, range(1, args.max_subject + 1))
    print(f"Created {n} SYNTHETIC NM clips in {args.output_dir}")


if __name__ == "__main__":
    main()
