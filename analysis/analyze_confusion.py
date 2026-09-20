from pathlib import Path
import pandas as pd

CSV_PATH = Path(
    "C:\\programming\\python_programme\\part_time\\skeleton\\gait-recognition\\results\\train-final-300-100-batch128_6242604\\test_confusion_matrix_cl.csv"
)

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

summary.to_csv("cl_identity_forensics.csv", index=False)
pairs.to_csv("cl_confusion_pairs.csv", index=False)
