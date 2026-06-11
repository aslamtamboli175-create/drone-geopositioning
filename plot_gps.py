import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("ground_truth.csv")

plt.figure(figsize=(8,6))
plt.plot(df["longitude"], df["latitude"])
plt.title("Drone Flight Path")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.grid(True)
plt.show()