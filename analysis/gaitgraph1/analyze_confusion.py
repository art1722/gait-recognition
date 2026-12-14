import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(
    description="Per-identity accuracy and confusion pairs from a CL confusion-matrix CSV."
)
parser.add_argument("confusion_csv", type=Path, help="e.g. <run_dir>/test_confusion_matrix_cl.csv")
parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
CSV_PATH = args.confusion_csv
args.output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH, index_col=0)

# Make labels consistent strings such as "075", "076", ...
df.index = df.index.astype(str).str.zfill(3)
df.columns = df.columns.astype(str).str.zfill(3)

rows = []

for true_id in df.index:
    row = df.loc[true_id]

    total = int(row.sum())
    correct = int(row.get(true_id, 0))
    accuracy = correct / total if total else 0.0

    wrong = row.copy()
    wrong.loc[true_id] = 0

    dominant_pred = wrong.idxmax()
    dominant_count = int(wrong.max())

    rows.append(
        {
            "true_id": true_id,
            "correct": correct,
            "total": total,
            "accuracy_percent": accuracy * 100,
            "dominant_wrong_pred": dominant_pred,
            "dominant_wrong_count": dominant_count,
        }
    )

summary = pd.DataFrame(rows).sort_values("accuracy_percent")

print("\n=== Worst CL identities ===")
print(summary.head(15).to_string(index=False))

print("\n=== Explicit subjects ===")
print(summary[summary["true_id"].isin(["080", "101", "119"])].to_string(index=False))

pairs = []

for true_id in df.index:
    for pred_id in df.columns:
        if true_id == pred_id:
            continue

        count = int(df.loc[true_id, pred_id])

        if count > 0:
            pairs.append(
                {
                    "true_id": true_id,
                    "pred_id": pred_id,
                    "count": count,
                }
            )

pairs = pd.DataFrame(pairs).sort_values("count", ascending=False)

print("\n=== Largest CL confusion pairs ===")
print(pairs.head(20).to_string(index=False))

summary.to_csv(args.output_dir / "analysis/gaitgraph1/cl_identity_forensics.csv", index=False)
pairs.to_csv(args.output_dir / "analysis/gaitgraph1/cl_confusion_pairs.csv", index=False)
