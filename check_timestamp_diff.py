import pandas as pd

gt = pd.read_csv("ground_truth.csv")
pred = pd.read_csv("test_output.csv")

print("GT first 10 timestamps:")
print(gt["timestamp"].head(10).tolist())

print("\nPred first 10 timestamps:")
print(pred["timestamp"].head(10).tolist())