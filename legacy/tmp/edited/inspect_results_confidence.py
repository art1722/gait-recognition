from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_RESULTS = Path(
    r"C:\programming\python_programme\part_time\skeleton\gait-recognition"
    r"\results\train-final-300-100-batch128_6275592"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect detailed GaitGraph retrieval results, with optional "
            "confidence analysis, focusing on one probe condition such as CL."
        )
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Result directory containing test_prediction_details.csv.",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default="CL",
        help="Probe condition to inspect, e.g. NM, BG, or CL.",
    )
    parser.add_argument(
        "--subject",
        type=int,
        help="Optional ground-truth subject to inspect, e.g. 101.",
    )
    parser.add_argument(
        "--predicted",
        type=int,
        help="Optional predicted subject filter, e.g. 84.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=15,
        help="Number of strongest confusions to print.",
    )
    parser.add_argument(
        "--save-prefix",
        type=str,
        default="inspection",
        help="Prefix for CSV summaries written into the result directory.",
    )
    return parser.parse_args()


def normalize_subject(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.astype("Int64")


def find_column(df: pd.DataFrame, candidates: list[str], *, required: bool = True) -> str | None:
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]

    if required:
        raise KeyError(
            f"Could not find any of columns {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def load_prediction_details(results_dir: Path) -> pd.DataFrame:
    path = results_dir / "test_prediction_details.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    df = pd.read_csv(path)

    col_true = find_column(
        df,
        ["true_subject", "probe_subject", "subject", "ground_truth", "gt_subject"],
    )
    col_pred = find_column(
        df,
        ["predicted_subject", "prediction", "pred_subject", "nearest_subject"],
    )
    col_condition = find_column(
        df,
        [
            "probe_condition_name",
            "condition",
            "probe_condition",
            "modality",
        ],
    )
    col_probe_seq = find_column(
        df,
        ["probe_sequence", "sequence", "probe_seq"],
        required=False,
    )
    col_probe_view = find_column(
        df,
        ["probe_view", "view", "probe_angle"],
        required=False,
    )
    col_gallery_seq = find_column(
        df,
        ["gallery_sequence", "gallery_seq"],
        required=False,
    )
    col_gallery_view = find_column(
        df,
        ["gallery_view", "gallery_angle"],
        required=False,
    )
    col_distance = find_column(
        df,
        ["distance", "nearest_distance", "nn_distance", "euclidean_distance"],
        required=False,
    )
    col_correct = find_column(
        df,
        ["correct", "is_correct"],
        required=False,
    )

    rename_map = {
        col_true: "true_subject",
        col_pred: "predicted_subject",
        col_condition: "condition",
    }

    if col_probe_seq:
        rename_map[col_probe_seq] = "probe_sequence"
    if col_probe_view:
        rename_map[col_probe_view] = "probe_view"
    if col_gallery_seq:
        rename_map[col_gallery_seq] = "gallery_sequence"
    if col_gallery_view:
        rename_map[col_gallery_view] = "gallery_view"
    if col_distance:
        rename_map[col_distance] = "distance"
    if col_correct:
        rename_map[col_correct] = "correct"

    df = df.rename(columns=rename_map).copy()

    df["true_subject"] = normalize_subject(df["true_subject"])
    df["predicted_subject"] = normalize_subject(df["predicted_subject"])
    df["condition"] = df["condition"].astype(str).str.upper()
    df["condition"] = (
        df["condition"]
            .str.replace("#1-2", "", regex=False)
            .str.replace("#5-6", "", regex=False)
    )

    if "correct" not in df.columns:
        df["correct"] = df["true_subject"] == df["predicted_subject"]
    else:
        if df["correct"].dtype != bool:
            df["correct"] = (
                df["correct"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"true": True, "false": False, "1": True, "0": False})
            )
            missing = df["correct"].isna()
            df.loc[missing, "correct"] = (
                df.loc[missing, "true_subject"]
                == df.loc[missing, "predicted_subject"]
            )

    return df


def load_confidence(results_dir: Path) -> pd.DataFrame | None:
    candidates = [
        results_dir / "test_confidence_by_clip.csv",
        results_dir / "confidence_by_clip.csv",
    ]

    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None

    df = pd.read_csv(path)

    col_subject = find_column(
        df,
        ["subject", "probe_subject", "true_subject"],
        required=False,
    )
    col_sequence = find_column(
        df,
        ["sequence", "probe_sequence"],
        required=False,
    )
    col_view = find_column(
        df,
        ["view", "probe_view"],
        required=False,
    )

    if not (col_subject and col_sequence and col_view):
        print(
            f"Warning: found {path.name}, but could not identify "
            "subject/sequence/view columns, so confidence join is skipped."
        )
        return None

    rename_map = {
        col_subject: "true_subject",
        col_sequence: "probe_sequence",
        col_view: "probe_view",
    }
    df = df.rename(columns=rename_map).copy()
    df["true_subject"] = normalize_subject(df["true_subject"])

    return df


def attach_confidence(pred: pd.DataFrame, conf: pd.DataFrame | None) -> pd.DataFrame:
    if conf is None:
        return pred

    needed = {"probe_sequence", "probe_view"}
    if not needed.issubset(pred.columns):
        print(
            "Warning: prediction CSV lacks probe_sequence/probe_view, "
            "so confidence join is skipped."
        )
        return pred

    merged = pred.merge(
        conf,
        on=["true_subject", "probe_sequence", "probe_view"],
        how="left",
        suffixes=("", "_confidence"),
    )
    return merged


def confusion_summary(df: pd.DataFrame) -> pd.DataFrame:
    totals = (
        df.groupby("true_subject", dropna=False)
        .size()
        .rename("total_gt_cases")
    )

    wrong = df[df["true_subject"] != df["predicted_subject"]].copy()

    summary = (
        wrong.groupby(["true_subject", "predicted_subject"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )

    summary = summary.merge(
        totals.reset_index(),
        on="true_subject",
        how="left",
    )

    summary["pct_of_gt_cases"] = (
        100.0 * summary["count"] / summary["total_gt_cases"]
    )

    return summary.sort_values(
        ["count", "pct_of_gt_cases"],
        ascending=[False, False],
    ).reset_index(drop=True)


def subject_summary(df: pd.DataFrame, subject: int) -> None:
    sdf = df[df["true_subject"] == subject].copy()

    if sdf.empty:
        print(f"\nNo rows found for ground-truth subject {subject}.")
        return

    total = len(sdf)
    correct = int(sdf["correct"].sum())

    print(f"\n=== Subject {subject:03d} ===")
    print(f"Total decisions : {total}")
    print(f"Correct         : {correct}")
    print(f"Accuracy        : {100.0 * correct / total:.2f}%")

    top_preds = (
        sdf.groupby("predicted_subject")
        .size()
        .rename("count")
        .sort_values(ascending=False)
    )

    print("\nTop predictions:")
    for pred_subject, count in top_preds.head(15).items():
        pct = 100.0 * count / total
        marker = " <- correct" if pred_subject == subject else ""
        print(f"  {int(pred_subject):03d}: {count:4d} ({pct:6.2f}%){marker}")


def print_group_counts(df: pd.DataFrame, column: str, title: str) -> None:
    if column not in df.columns:
        return

    counts = (
        df.groupby(column, dropna=False)
        .size()
        .rename("count")
        .sort_values(ascending=False)
    )

    print(f"\n=== {title} ===")
    print(counts.to_string())


def print_confidence_summary(df: pd.DataFrame) -> None:
    confidence_columns = [
        c
        for c in df.columns
        if "conf" in str(c).lower()
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not confidence_columns:
        print("\nNo numeric confidence columns were available after the join.")
        return

    preferred = [
        c for c in confidence_columns
        if str(c).lower() in {
            "mean_confidence",
            "median_confidence",
            "min_confidence",
            "p10_confidence",
            "fraction_below_0_5",
        }
    ]

    cols = preferred if preferred else confidence_columns[:8]

    print("\n=== Confidence summary ===")

    for col in cols:
        overall = pd.to_numeric(df[col], errors="coerce")
        correct = pd.to_numeric(df.loc[df["correct"], col], errors="coerce")
        wrong = pd.to_numeric(df.loc[~df["correct"], col], errors="coerce")

        print(f"\n{col}")
        print(f"  all       : {overall.mean():.4f}")
        print(f"  correct   : {correct.mean():.4f}" if correct.notna().any() else "  correct   : n/a")
        print(f"  incorrect : {wrong.mean():.4f}" if wrong.notna().any() else "  incorrect : n/a")


def main() -> None:
    args = parse_args()

    results_dir = args.results.resolve()
    print(f"Results directory: {results_dir}")

    pred = load_prediction_details(results_dir)
    conf = load_confidence(results_dir)
    df = attach_confidence(pred, conf)

    condition = args.condition.upper()
    df = df[df["condition"] == condition].copy()

    if df.empty:
        raise RuntimeError(
            f"No rows found for condition {condition}. "
            f"Available conditions: {sorted(pred['condition'].dropna().unique())}"
        )

    print(f"\nCondition: {condition}")
    print(f"Rows     : {len(df)}")

    summary = confusion_summary(df)

    print(f"\n=== Top {args.top} {condition} confusions ===")
    if summary.empty:
        print("No incorrect predictions found.")
    else:
        display_cols = [
            "true_subject",
            "predicted_subject",
            "count",
            "total_gt_cases",
            "pct_of_gt_cases",
        ]
        print(
            summary[display_cols]
            .head(args.top)
            .to_string(
                index=False,
                formatters={
                    "true_subject": lambda x: f"{int(x):03d}",
                    "predicted_subject": lambda x: f"{int(x):03d}",
                    "pct_of_gt_cases": lambda x: f"{x:.2f}%",
                },
            )
        )

    summary_path = results_dir / f"{args.save_prefix}_{condition.lower()}_top_confusions.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved: {summary_path}")

    if args.subject is not None:
        subject = int(args.subject)
        subject_df = df[df["true_subject"] == subject].copy()

        subject_summary(df, subject)

        if args.predicted is not None:
            predicted = int(args.predicted)
            subject_df = subject_df[
                subject_df["predicted_subject"] == predicted
            ].copy()
            print(
                f"\nFiltering to {subject:03d} -> {predicted:03d}: "
                f"{len(subject_df)} rows"
            )

        print_group_counts(
            subject_df,
            "probe_sequence",
            f"{subject:03d} probe sequence counts",
        )
        print_group_counts(
            subject_df,
            "probe_view",
            f"{subject:03d} probe view counts",
        )
        print_group_counts(
            subject_df,
            "gallery_sequence",
            f"{subject:03d} gallery sequence counts",
        )
        print_group_counts(
            subject_df,
            "gallery_view",
            f"{subject:03d} gallery view counts",
        )

        if "distance" in subject_df.columns:
            distances = pd.to_numeric(
                subject_df["distance"],
                errors="coerce",
            )
            if distances.notna().any():
                print("\n=== Distance summary ===")
                print(distances.describe().to_string())

        print_confidence_summary(subject_df)

        detail_path = (
            results_dir
            / f"{args.save_prefix}_{condition.lower()}_subject_{subject:03d}"
            f"{'_to_' + format(int(args.predicted), '03d') if args.predicted is not None else ''}.csv"
        )
        subject_df.to_csv(detail_path, index=False)
        print(f"\nSaved: {detail_path}")

        columns_to_show = [
            c
            for c in [
                "true_subject",
                "probe_sequence",
                "probe_view",
                "predicted_subject",
                "gallery_sequence",
                "gallery_view",
                "distance",
                "correct",
                "mean_confidence",
                "median_confidence",
                "min_confidence",
                "p10_confidence",
            ]
            if c in subject_df.columns
        ]

        if columns_to_show and not subject_df.empty:
            print("\n=== Matching rows ===")
            print(
                subject_df[columns_to_show]
                .sort_values(
                    [c for c in ["probe_sequence", "probe_view", "distance"] if c in columns_to_show]
                )
                .to_string(index=False)
            )


if __name__ == "__main__":
    main()
