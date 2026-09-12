"""Create explicitly SYNTHETIC skeletons for plumbing checks, never benchmark scores."""

from pathlib import Path
import argparse
import json
import pickle
import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New folder containing subject directories",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(123)
    # 15 identities per dev side; final training also includes 060–074.
    subjects = list(range(1, 16)) + list(range(60, 75)) + list(range(75, 90))
    count = 0
    for subject in subjects:
        identity = rng.normal(0, 0.3, size=(1, 17, 2))
        for sequence in ("nm-01", "nm-05", "bg-01", "cl-01"):
            for angle in range(0, 181, 18):
                length = 37 + count % 37
                skeleton = np.empty((length, 17, 3), dtype=np.float32)
                skeleton[:, :, :2] = identity + rng.normal(
                    0, 0.02, size=(length, 17, 2)
                )
                skeleton[:, :, 2] = rng.uniform(0.8, 1.0, size=(length, 17))
                path = (
                    args.output_dir
                    / f"{subject:03d}"
                    / sequence
                    / f"{angle:03d}"
                    / f"{angle:03d}.pkl"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as stream:
                    pickle.dump(skeleton, stream)
                count += 1
    with (args.output_dir / "_SYNTHETIC.json").open("w") as stream:
        json.dump(
            {
                "synthetic": True,
                "seed": 123,
                "files": count,
                "purpose": "Smoke checks only; incomplete CASIA-B layout, not research results",
            },
            stream,
            indent=2,
        )
    print(
        f"Created {count} SYNTHETIC clips in {args.output_dir}. Missing-file warnings are expected."
    )


if __name__ == "__main__":
    main()
