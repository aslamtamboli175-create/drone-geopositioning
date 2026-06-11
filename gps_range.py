import pandas as pd

df = pd.read_csv("ground_truth.csv")

print("Latitude Min :", df["latitude"].min())
print("Latitude Max :", df["latitude"].max())

print("Longitude Min:", df["longitude"].min())
print("Longitude Max:", df["longitude"].max())