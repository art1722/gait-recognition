"""Download and verify the official GaitGraph2 v0.1 source + weights (run once, with internet).

LANTA: run on the login node, because (as far as we know) compute nodes cannot reach GitHub.
Every file is checked against the SHA-256 recorded in gaitrec/gaitgraph2/constants.py.

  python scripts/gaitgraph2/fetch_gg2_assets.py --assets-dir external/gaitgraph2_v0.1

If GitHub is blocked, copy model_weights.zip and source_v0.1.zip (e.g. from Google Drive
`gait-recognition/pretrained_cache/`) into --assets-dir and rerun with --offline to verify.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--offline", action="store_true", help="Verify/extract only; never download")
    args = p.parse_args(argv)
    from gaitrec.gaitgraph2.assets import casia_b_checkpoint_path, get_official_assets
    source, checkpoint_root = get_official_assets(args.assets_dir, project_dir=None, cache_on_drive=False,
                                                  include_weights=True, allow_download=not args.offline)
    casia = casia_b_checkpoint_path(args.assets_dir)
    print("Source:", source)
    print("OUMVLP checkpoints:", checkpoint_root)
    print("Official CASIA-B checkpoint:", casia)
    print("All official assets verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
