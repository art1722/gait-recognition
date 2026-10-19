"""Figures (V3 cells 5 and 29). Every function saves files; ``show=True`` also displays
inline (Colab). On a headless Slurm node Matplotlib falls back to the Agg backend."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import NM_VIEWS


def _finish(fig, show):
    if show:
        plt.show()
    plt.close(fig)


def draw_loss_curves(ax, history, title):
    trained = history[(history["epoch"] > 0) & history["train_loss"].notna()]
    ax.plot(trained["epoch"], trained["train_loss"], color="tab:blue",
            label="Train optimization loss (stochastic batches)")
    for column, color, label in [("train_eval_loss", "tab:orange", "Train eval loss (fixed P×K, model.eval)"),
                                 ("val_eval_loss", "tab:green", "Validation eval loss (fixed P×K, model.eval)")]:
        if column in history and history[column].notna().any():
            measured = history.dropna(subset=[column])
            ax.plot(measured["epoch"], measured[column], color=color, label=label)
    ax.set(xlabel="Epoch", ylabel="SupCon loss", title=title)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)


def plot_history(history, output_dir, title, show=False):
    history = pd.DataFrame(history)
    if history.empty or "epoch" not in history or "train_loss" not in history:
        print("No usable training history:", title)
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    has_dev = "dev_rank1_percent" in history and history["dev_rank1_percent"].notna().any()
    fig, axes = plt.subplots(1, 2 if has_dev else 1,
                             figsize=(11, 4) if has_dev else (7, 4), constrained_layout=True)
    axes = np.atleast_1d(axes)
    draw_loss_curves(axes[0], history, title)
    validated = None
    if has_dev:
        validated = history.dropna(subset=["dev_rank1_percent"])
        axes[1].plot(validated["epoch"], validated["dev_rank1_percent"], marker="o")
        axes[1].set(xlabel="Epoch", ylabel="Development NM Rank-1 (%)", ylim=(0, 100))
        axes[1].grid(alpha=.25)
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    _finish(fig, show)
    # Standalone loss figure for the progress update, also for paused runs.
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    draw_loss_curves(ax, history, title)
    fig.savefig(output_dir / "loss_curve.png", dpi=180)
    if all(column in history and history[column].notna().any() for column in ["train_eval_loss", "val_eval_loss"]):
        fig.savefig(output_dir / "train_validation_loss_all_three.png", dpi=180)
    _finish(fig, show)
    if has_dev:
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        ax.plot(validated["epoch"], validated["dev_rank1_percent"], marker="o")
        ax.set(xlabel="Epoch", ylabel="Development NM Rank-1 (%)", ylim=(0, 100), title=title)
        ax.grid(alpha=.25)
        fig.savefig(output_dir / "dev_rank1_curve.png", dpi=180)
        _finish(fig, show)


def export_histories(paths, destination, show=False):
    for idx, raw_path in enumerate(paths):
        path = Path(raw_path)
        if not path.is_file():
            print("History not found; skipped:", path)
            continue
        history = pd.read_csv(path)
        # Keep original histories untouched and label old frame settings explicitly.
        output = Path(destination) / f"history_{idx}_{path.parent.name}"
        output.mkdir(parents=True, exist_ok=True)
        history.to_csv(output / "training_history.csv", index=False)
        plot_history(history, output, f"Existing run: {path.parent.parent.name}/{path.parent.name}", show)


def export_identity_confusion(prediction_path, show=False):
    prediction_path = Path(prediction_path)
    if not prediction_path.is_file():
        print("Prediction CSV not found; skipped:", prediction_path)
        return None
    predictions = pd.read_csv(prediction_path, dtype={"probe_subject": str, "predicted_subject": str,
                                                      "gallery_view": str, "probe_view": str})
    required = {"probe_subject", "predicted_subject", "gallery_view", "probe_view"}
    if predictions.empty or not required.issubset(predictions.columns):
        raise ValueError(f"Invalid Rank-1 prediction CSV: {prediction_path}")
    if predictions[list(required)].isna().any().any():
        raise ValueError("Missing identity/view in Rank-1 prediction CSV")
    for column in required:
        predictions[column] = predictions[column].str.zfill(3)
    if (predictions["gallery_view"] == predictions["probe_view"]).any():
        raise ValueError("Identity confusion expects the same cross-view protocol: identical views excluded")
    labels = sorted(set(predictions["probe_subject"]) | set(predictions["predicted_subject"]))
    lookup = {label: i for i, label in enumerate(labels)}
    counts = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for true, predicted in zip(predictions["probe_subject"], predictions["predicted_subject"]):
        counts[lookup[true], lookup[predicted]] += 1
    row_totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(counts*100., row_totals, out=np.zeros_like(counts, dtype=float), where=row_totals != 0)
    prefix = prediction_path.name.removesuffix("_nm_predictions.csv")
    destination = prediction_path.parent
    for suffix, values in [("counts", counts), ("row_percent", percentages)]:
        table = pd.DataFrame(values, index=labels, columns=labels)
        table.index.name = "true_subject / predicted_subject"
        table.to_csv(destination / f"{prefix}_nm_identity_confusion_{suffix}.csv")
    fig, ax = plt.subplots(figsize=(max(7, len(labels)*.18+2), max(6, len(labels)*.18+1)), constrained_layout=True)
    image = ax.imshow(percentages, vmin=0, vmax=100, cmap="viridis")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6 if len(labels) > 25 else 8)
    ax.set_yticks(range(len(labels)), labels, fontsize=6 if len(labels) > 25 else 8)
    ax.set(xlabel="Predicted identity", ylabel="True identity",
           title=f"{prefix}: NM identity confusion\nPooled cross-view Rank-1 decisions; row-normalized (%)")
    fig.colorbar(image, ax=ax, label="Percent of decisions for the true identity")
    png = destination / f"{prefix}_nm_identity_confusion.png"
    fig.savefig(png, dpi=200)
    _finish(fig, show)
    metadata = {"prediction_csv": str(prediction_path), "labels": labels, "decisions": int(counts.sum()),
                "pooled_decision_accuracy_percent": float(np.trace(counts)/counts.sum()*100),
                "normalization": "rows sum to 100 percent for represented true identities",
                "protocol": "aggregate all available NM cross-view Rank-1 decisions; same-view excluded",
                "interpretation": "Each probe is evaluated against multiple gallery views. Pooled accuracy is "
                                  "diagnostic; retain the separately reported view-macro Rank-1 as the benchmark score."}
    (destination / f"{prefix}_nm_identity_confusion.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Identity confusion saved:", png)
    return counts, percentages, labels


def plot_probe_views(rank_results, plot_root, mode, sequence_length, show=False):
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for label, result in rank_results.items():
        ax.plot([int(v) for v in NM_VIEWS], result["by_probe"], marker="o", label=label)
    ax.set(xlabel="Probe view (degrees)", ylabel="NM Rank-1 (%)", ylim=(0, 100),
           title=f"{mode}: {sequence_length} frames, identical views excluded")
    ax.set_xticks([int(v) for v in NM_VIEWS])
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(Path(plot_root) / "nm_rank1_by_probe_view.png", dpi=180)
    _finish(fig, show)
    for label, result in rank_results.items():
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        image = ax.imshow(np.ma.masked_invalid(result["matrix"]), vmin=0, vmax=100, cmap="viridis")
        ax.set_xticks(range(11), NM_VIEWS, rotation=45)
        ax.set_yticks(range(11), NM_VIEWS)
        ax.set(xlabel="Probe view", ylabel="Gallery view", title=f"{label}: {mode}, {sequence_length} frames")
        fig.colorbar(image, ax=ax, label="Rank-1 (%)")
        fig.savefig(Path(plot_root) / f"{label}_nm_crossview_heatmap.png", dpi=180)
        _finish(fig, show)


def scope_comparison(cfg, variant, show=False, display_fn=print):
    """Optional matched-scope comparison from saved run folders (V3 cell 29). No training."""
    run_root = cfg.run_root
    candidate_roots = [run_root] + [Path(p) for p in cfg.comparison_run_dirs]
    for tag in ["all", "projection", f"last_blocks{cfg.last_backbone_blocks}"]:
        candidate_roots.append(run_root.parent /
                               f"{cfg.run_name}_{cfg.mode}_{cfg.initialization}_T{cfg.sequence_length}_{tag}")
    candidate_roots = list(dict.fromkeys(candidate_roots))
    runs = []
    for root in candidate_roots:
        folder = root / variant
        cfg_path = folder / "training_config.json"
        history_path = folder / "training_history.csv"
        state_path = folder / "training_status.json"
        if not all(p.is_file() for p in [cfg_path, history_path, state_path]):
            continue
        run_cfg = json.loads(cfg_path.read_text())
        state = json.loads(state_path.read_text())
        if not state["complete"]:
            print("Optional comparison pending; run incomplete:", folder)
            continue
        if run_cfg["trainable_scope"] not in {"all", "projection", "last_blocks"}:
            continue
        runs.append((root, run_cfg, pd.read_csv(history_path), state))
    comparable = []
    for run in runs:
        if not comparable:
            comparable.append(run)
            continue
        reference = comparable[0][1]
        keys = (set(reference) | set(run[1])) - {"trainable_scope", "last_backbone_blocks"}
        differences = [key for key in sorted(keys) if reference.get(key) != run[1].get(key)]
        if differences:
            print("Not a controlled scope comparison; settings differ:", run[0], differences)
            continue
        comparable.append(run)
    if len(comparable) < 2:
        print("Only one matched completed scope (or none); scope comparison skipped:", variant)
        return None
    dev = cfg.mode == "dev"
    fig, axes = plt.subplots(1, 2 if dev else 1, figsize=(11, 4) if dev else (7, 4), constrained_layout=True)
    axes = np.atleast_1d(axes)
    comparison_rows = []
    for root, run_cfg, hist, state in comparable:
        scope = run_cfg["trainable_scope"]
        label = f"last_blocks{run_cfg['last_backbone_blocks']}" if scope == "last_blocks" else scope
        trained = hist[hist["epoch"] > 0]
        axes[0].plot(trained["epoch"], trained["train_loss"], label=label)
        if dev:
            valid = hist.dropna(subset=["dev_rank1_percent"])
            axes[1].plot(valid["epoch"], valid["dev_rank1_percent"], marker="o", label=label)
        comparison_rows.append({"variant": variant, "mode": cfg.mode, "scope": scope,
                                "last_backbone_blocks": run_cfg.get("last_backbone_blocks"),
                                "epochs": run_cfg["epochs"], "sequence_length": run_cfg["sequence_length"],
                                "last_train_loss": float(trained.iloc[-1]["train_loss"]),
                                "best_dev_rank1_percent": state["best_dev_rank1_percent"],
                                "best_epoch": state["best_dev_epoch"],
                                "controlled_settings_match": True, "run_root": str(root)})
    axes[0].set(xlabel="Epoch", ylabel="Training SupCon loss", title=f"{variant}: matched training scopes")
    if dev:
        axes[1].set(xlabel="Epoch", ylabel="Development NM Rank-1 (%)", ylim=(0, 100))
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(cfg.plot_root / f"{variant}_scope_comparison.png", dpi=180)
    _finish(fig, show)
    table = pd.DataFrame(comparison_rows)
    table.to_csv(cfg.plot_root / f"{variant}_scope_comparison.csv", index=False)
    display_fn(table)
    return table
