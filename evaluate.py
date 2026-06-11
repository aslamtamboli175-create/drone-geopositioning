import pandas as pd
import numpy as np

def haversine(lat1, lon1, lat2, lon2):
    R = 6371000

    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)

    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

    return R * c


pred = pd.read_csv("test_output.csv")
gt = pd.read_csv("ground_truth.csv")

n = min(len(pred), len(gt))

errors = []

success_5m = 0
success_20m = 0

for i in range(n):

    err = haversine(
        pred.iloc[i]["latitude"],
        pred.iloc[i]["longitude"],
        gt.iloc[i]["latitude"],
        gt.iloc[i]["longitude"]
    )

    errors.append(err)

    if err < 5:
        success_5m += 1
    if err < 20:
        success_20m += 1

errors = np.array(errors)

mean_err = np.mean(errors)
median_err = np.median(errors)
std_err = np.std(errors)
var_err = np.var(errors)

recall_5 = (success_5m / n) * 100
recall_20 = (success_20m / n) * 100

precision_5 = recall_5
precision_20 = recall_20

success_rate = (n / len(gt)) * 100

print("\n FINAL RESULTS")
print("----------------------")
print("Total Images:", n)

print("\n ERROR METRICS")
print("Mean Error (m):", mean_err)
print("Median Error (m):", median_err)
print("Std Dev (m):", std_err)
print("Variance:", var_err)

print("\n RECALL METRICS (%)")
print("Recall @ 5m:", recall_5)
print("Recall @ 20m:", recall_20)

print("\n PRECISION METRICS (%)")
print("Precision @ 5m:", precision_5)
print("Precision @ 20m:", precision_20)

print("\n SUCCESS RATE (%)")
print(success_rate)