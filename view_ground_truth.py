import pandas as pd

df = pd.read_csv("ground_truth.csv")

print("Columns:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())

print("\nTotal Rows:", len(df))