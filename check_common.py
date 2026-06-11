import pandas as pd

gt = pd.read_csv("ground_truth.csv")
pred = pd.read_csv("test_output.csv")

gt_ts = set(gt["timestamp"])
pred_ts = set(pred["timestamp"])

common = gt_ts.intersection(pred_ts)

print("GT:", len(gt_ts))
print("Pred:", len(pred_ts))
print("Common:", len(common))

print("\nFirst 20 common timestamps:")
print(sorted(list(common))[:20])