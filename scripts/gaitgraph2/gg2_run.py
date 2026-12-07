"""Run one GaitGraph2 stage (V4). Same pipeline as notebooks/gg2_colab.ipynb.

Examples
--------
  python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/gg2_lanta.yaml --stage frozen
  python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/gg2_lanta.yaml --mode final --set run_official_casia_b=true
  python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/gg2_lanta.yaml --set run_name=smoke epochs=2 steps_per_epoch=2
  python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/gg2_lanta.yaml --inspect      # resume position, CPU only
  python scripts/gaitgraph2/gg2_run.py --config configs/gaitgraph2/gg2_lanta.yaml --print-config # resolved settings, no run

Precedence: --set > --mode/--stage/--run-name > YAML > built-in defaults.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # works without `pip install -e .`


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="YAML preset, e.g. configs/gaitgraph2/gg2_lanta.yaml")
    p.add_argument("--mode", choices=["dev", "final"])
    p.add_argument("--stage", choices=["audit", "frozen", "train", "plots"])
    p.add_argument("--run-name")
    p.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override any config field; values are YAML (60, null, true, [alphapose])",
    )
    p.add_argument("--inspect", action="store_true", help="Inspect last.pt of the configured run and exit")
    p.add_argument("--print-config", action="store_true", help="Print the resolved config and exit")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    from gaitrec.gaitgraph2.config import load_config, parse_override

    overrides = {}
    for name, value in [("mode", args.mode), ("stage", args.stage), ("run_name", args.run_name)]:
        if value is not None:
            overrides[name] = value
    for item in args.set:
        key, value = parse_override(item)
        overrides[key] = value
    cfg = load_config(args.config, overrides)
    if args.print_config:
        print(json.dumps({**cfg.to_dict(), "run_root": str(cfg.run_root)}, indent=2))
        return 0
    if args.inspect:
        from gaitrec.gaitgraph2.pipeline import inspect_last_checkpoint

        for variant in cfg.model_variants:
            inspect_last_checkpoint(cfg, variant)
        return 0
    from gaitrec.gaitgraph2.pipeline import run

    result = run(cfg)
    print(
        json.dumps(
            {
                "run_root": result["run_root"],
                "frozen": [(r["model"], round(r["nm_rank1_percent"], 2)) for r in result["frozen_rows"]],
                "selected": [
                    (r["model"], r["selected_epoch"], round(r["selected_nm_rank1_percent"], 2))
                    for r in result["summary_rows"]
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
