import pandas as pd
import numpy as np

gt = pd.read_csv("ground_truth.csv")
pred = pd.read_csv("test_output.csv")

print("=" * 50)
print("ROWS")
print("=" * 50)

print("Ground Truth:", len(gt))
print("Prediction:", len(pred))

print("\nGT Columns:")
print(gt.columns.tolist())

print("\nPred Columns:")
print(pred.columns.tolist())

print("\nFirst GT Rows:")
print(gt.head())

print("\nFirst Pred Rows:")
print(pred.head())

if "timestamp" in gt.columns and "timestamp" in pred.columns:

    merged = pd.merge(
        pred,
        gt,
        on="timestamp"
    )

    print("\nMerged Rows:", len(merged))

    print("\nMerged Head:")
    print(merged.head())

else:
    print("\nNo timestamp column found.")