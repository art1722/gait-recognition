"""Evaluation reporting and atomic training-history CSV output."""

from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
from .constants import VIEWS

PROBES = ["NM#5-6", "BG#1-2", "CL#1-2"]


def write_rank1_csv(result, path):
    """Same header, row order, percentage units and four decimals as legacy 08_2."""
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["probe"] + VIEWS + ["mean"])
        for i, probe in enumerate(result["probe_names"]):
            values = list(result["rank1_by_view"][i] * 100.0) + [
                result["rank1_means"][i] * 100.0
            ]
            writer.writerow([probe] + [f"{value:.4f}" for value in values])


def _read_rank1(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))
    if not rows or rows[0] != ["probe"] + VIEWS + ["mean"]:
        raise ValueError(f"Unexpected Rank-1 CSV header in {path}")
    if len(rows) != 4 or [row[0] for row in rows[1:]] != PROBES:
        raise ValueError(f"Expected exactly three ordered NM/BG/CL rows in {path}")
    if any(len(row) != 13 for row in rows[1:]):
        raise ValueError(f"Expected 11 views plus mean in every row of {path}")
    result = np.asarray([[float(x) for x in row[1:]] for row in rows[1:]], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite Rank-1 values in {path}; cannot pass regression")
    return result


def compare_rank1_csv(actual_path, baseline_path, *, atol_pp=0.0):
    """Compare ALL 36 cells in percentage points, with zero tolerance by default."""
    if not np.isfinite(atol_pp) or atol_pp < 0:
        raise ValueError("atol_pp must be finite and nonnegative")
    actual, baseline = _read_rank1(actual_path), _read_rank1(baseline_path)
    differences = np.abs(actual - baseline)
    return {
        "passed": bool(np.all(differences <= atol_pp)),
        "compared_cells": 36,
        "atol_percentage_points": float(atol_pp),
        "max_abs_difference_percentage_points": float(differences.max()),
        "different_cells": [
            {
                "condition": PROBES[i],
                "view_or_mean": (VIEWS + ["mean"])[j],
                "actual": float(actual[i, j]),
                "baseline": float(baseline[i, j]),
            }
            for i, j in np.argwhere(differences > atol_pp)
        ],
    }


def write_evaluation_report(result, cfg, *, epoch, metadata, plots=True):
    """Write test/validation CSV, condition confusion counts, plots and provenance."""
    folder = cfg.output_dir
    csv_path = folder / f"{cfg.eval_label}_rank1_results.csv"
    write_rank1_csv(result, csv_path)
    labels = [int(subject) for subject in cfg.eval_subjects]
    positions = {label: i for i, label in enumerate(labels)}
    matrices = {}
    for probe, short in zip(PROBES, ("nm", "bg", "cl")):
        predictions = result["predictions_by_condition"][probe]
        matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
        for true, pred in zip(predictions["true"], predictions["pred"]):
            matrix[positions[true], positions[pred]] += 1
        matrices[probe] = matrix
        with (folder / f"{cfg.eval_label}_confusion_matrix_{short}.csv").open(
            "w", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["true/pred"] + [f"{x:03d}" for x in labels])
            for label, row in zip(labels, matrix):
                writer.writerow([f"{label:03d}"] + row.tolist())
    prediction_records = result.get("prediction_records", [])

    if prediction_records:
        prediction_details_path = folder / f"{cfg.eval_label}_prediction_details.csv"

        base_fieldnames = [
            "probe_condition_name",
            "probe_condition_id",
            "true_subject",
            "predicted_subject",
            "probe_sequence",
            "probe_view",
            "gallery_subject",
            "gallery_condition_id",
            "gallery_sequence",
            "gallery_view",
            "distance",
            "correct",
        ]
        extra_fieldnames = [
            key for key in prediction_records[0] if key not in base_fieldnames
        ]
        fieldnames = base_fieldnames + extra_fieldnames

        with prediction_details_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(prediction_records)

    confidence_stats = result.get("confidence_stats", {})
    if confidence_stats:
        condition_names = {0: "NM", 1: "BG", 2: "CL"}
        confidence_rows = []
        for (subject, condition_id, sequence, view), stats in sorted(
            confidence_stats.items()
        ):
            confidence_rows.append(
                {
                    "subject": int(subject),
                    "condition_id": int(condition_id),
                    "condition": condition_names[int(condition_id)],
                    "sequence": int(sequence),
                    "view": int(view),
                    **stats,
                }
            )

        confidence_path = folder / f"{cfg.eval_label}_confidence_by_clip.csv"
        confidence_fieldnames = list(confidence_rows[0].keys())
        with confidence_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=confidence_fieldnames)
            writer.writeheader()
            writer.writerows(confidence_rows)

    if prediction_records and "probe_mean_confidence" in prediction_records[0]:
        # Correct-vs-incorrect confidence summary by condition.
        summary_path = folder / f"{cfg.eval_label}_confidence_correct_vs_incorrect.csv"
        summary_rows = []
        for probe in PROBES:
            for correct_value in (False, True):
                rows = [
                    row
                    for row in prediction_records
                    if row["probe_condition_name"] == probe
                    and bool(row["correct"]) == correct_value
                ]
                if not rows:
                    continue
                values = np.asarray(
                    [row["probe_mean_confidence"] for row in rows], dtype=float
                )
                summary_rows.append(
                    {
                        "probe_condition_name": probe,
                        "correct": correct_value,
                        "n_predictions": len(rows),
                        "mean_confidence": float(values.mean()),
                        "median_confidence": float(np.median(values)),
                        "p10_confidence": float(np.percentile(values, 10)),
                    }
                )
        with summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

        # Accuracy by within-condition confidence quartile. Each row here is one
        # probe-vs-gallery-view retrieval decision, matching the Rank-1 protocol.
        accuracy_path = folder / f"{cfg.eval_label}_accuracy_vs_confidence.csv"
        accuracy_rows = []
        for probe in PROBES:
            rows = [
                row
                for row in prediction_records
                if row["probe_condition_name"] == probe
            ]
            if not rows:
                continue
            values = np.asarray(
                [row["probe_mean_confidence"] for row in rows], dtype=float
            )
            edges = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
            for quartile_index in range(4):
                lo = edges[quartile_index]
                hi = edges[quartile_index + 1]
                if quartile_index < 3:
                    selected = [
                        row for row in rows if lo <= row["probe_mean_confidence"] < hi
                    ]
                else:
                    selected = [
                        row for row in rows if lo <= row["probe_mean_confidence"] <= hi
                    ]
                if not selected:
                    continue
                correct_count = sum(bool(row["correct"]) for row in selected)
                selected_values = np.asarray(
                    [row["probe_mean_confidence"] for row in selected], dtype=float
                )
                accuracy_rows.append(
                    {
                        "probe_condition_name": probe,
                        "confidence_quartile": f"Q{quartile_index + 1}",
                        "confidence_min": float(lo),
                        "confidence_max": float(hi),
                        "n_predictions": len(selected),
                        "mean_confidence": float(selected_values.mean()),
                        "accuracy_percent": 100.0 * correct_count / len(selected),
                    }
                )
        with accuracy_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(accuracy_rows[0].keys()))
            writer.writeheader()
            writer.writerows(accuracy_rows)

    if plots:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        angles = [int(v) for v in VIEWS]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for i, probe in enumerate(PROBES):
            ax.plot(angles, result["rank1_by_view"][i] * 100, marker="o", label=probe)
        ax.set(
            xlabel="Probe view angle (degrees)",
            ylabel="Rank-1 (%)",
            title=f"{cfg.eval_label.capitalize()} Rank-1 — epoch {epoch}",
        )
        ax.set_xticks(angles)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f"{cfg.eval_label}_rank1_by_view_nm_bg_cl.png", dpi=150)
        plt.close(fig)
        for probe, short in zip(PROBES, ("nm", "bg", "cl")):
            fig, ax = plt.subplots(figsize=(11, 11))
            ConfusionMatrixDisplay(
                matrices[probe], display_labels=[f"{x:03d}" for x in labels]
            ).plot(ax=ax, xticks_rotation=90, include_values=False, colorbar=False)
            ax.set_title(f"{cfg.eval_label.capitalize()} — {probe}; epoch {epoch}")
            fig.tight_layout()
            fig.savefig(
                folder / f"{cfg.eval_label}_confusion_matrix_{short}.png", dpi=150
            )
            plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(22, 7))
        maximum = max(int(m.max()) for m in matrices.values())
        for ax, probe in zip(axes, PROBES):
            ConfusionMatrixDisplay(
                matrices[probe], display_labels=[f"{x:03d}" for x in labels]
            ).plot(
                ax=ax,
                xticks_rotation=90,
                include_values=False,
                colorbar=False,
                im_kw={"vmin": 0, "vmax": maximum},
            )
            ax.set_title(probe)
        fig.suptitle(
            f"{cfg.eval_label.capitalize()} confusion matrices — epoch {epoch}"
        )
        fig.tight_layout()
        fig.savefig(
            folder / f"{cfg.eval_label}_confusion_matrices_nm_bg_cl.png", dpi=150
        )
        plt.close(fig)
    metadata = dict(
        metadata,
        evaluation_role=cfg.eval_label,
        evaluated_epoch=epoch,
        rank1_nm_bg_cl_percent=(result["rank1_means"] * 100).tolist(),
        rank1_macro_mean_percent=result["rank1_macro_mean"] * 100,
    )
    with (folder / "evaluation_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, allow_nan=False)
    return csv_path


HISTORY_FIELDNAMES = [
    "epoch",
    "phase",
    "phase_epoch",
    "learning_rate",
    "train_supcon_loss",
    "train_eval_supcon_loss",
    "train_retrieval_accuracy",
    "val_supcon_loss",
    "val_nm_rank1_percent",
    "val_bg_rank1_percent",
    "val_cl_rank1_percent",
    "val_mean_rank1_percent",
    "train_subset_nm_rank1_percent",
    "train_subset_bg_rank1_percent",
    "train_subset_cl_rank1_percent",
    "train_subset_mean_rank1_percent",
]


def write_training_history(history, path):
    """Write after every epoch so a Colab disconnect does not erase the table."""

    temp_path = Path(path).with_suffix(".csv.tmp")
    with open(temp_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(history)
    temp_path.replace(Path(path))


def write_training_metadata(
    runtime,
    training,
    *,
    selected,
    selected_epoch,
    eval_loss,
    train_loss,
    result,
    plot_paths,
):
    """Training provenance with JSON null for unmeasured/non-finite fields."""
    from dataclasses import asdict
    import hashlib
    import math
    import subprocess
    import sys
    import torch

    cfg = runtime.cfg
    digest = hashlib.sha256()
    with selected.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(cfg.gaitgraph_repo), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(cfg.gaitgraph_repo), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None

    def clean(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    metadata = clean(
        {
            "operation": "train",
            "config": asdict(cfg),
            "completed_epoch": training["completed_epoch"],
            "selected_epoch": selected_epoch,
            "selected_checkpoint": selected.resolve(),
            "checkpoint_sha256": digest.hexdigest(),
            "selected_checkpoint_policy": cfg.selected_checkpoint,
            "configured_schedule_epochs": cfg.schedule_epochs,
            "stopped_before_schedule_end": training["completed_epoch"]
            < sum(cfg.schedule_epochs),
            "smoke_run": cfg.is_smoke_test,
            "max_batches_per_epoch": cfg.max_batches_per_epoch,
            "per_epoch_evaluation": cfg.per_epoch_eval,
            "test_evaluated_after_training": cfg.split == "final",
            "train_subjects": cfg.train_subjects,
            "eval_subjects": cfg.eval_subjects,
            "reserved_test_subjects": cfg.reserved_test_subjects,
            "best_state": training["best_state"],
            "selected_train_eval_supcon_loss": train_loss,
            "selected_eval_supcon_loss": eval_loss,
            "rank1_nm_bg_cl_percent": (result["rank1_means"] * 100).tolist(),
            "rank1_macro_mean_percent": result["rank1_macro_mean"] * 100,
            "same_view_excluded": True,
            "training_history": cfg.training_history_path,
            "training_plots": plot_paths,
            "device": str(runtime.device),
            "use_amp": runtime.use_amp,
            "python_version": sys.version,
            "torch_version": str(torch.__version__),
            "numpy_version": str(np.__version__),
            "upstream_git_commit": commit,
            "upstream_worktree_dirty": dirty,
            **runtime.data_stats,
        }
    )
    with (cfg.output_dir / "experiment_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    return metadata
