import pandas as pd
import os

df = pd.read_csv("ground_truth.csv")

image_files = sorted(os.listdir("dron_img"))

first_image = image_files[0]
image_timestamp = float(first_image.replace(".png", ""))

print("Image Timestamp:", image_timestamp)

closest_row = df.iloc[(df["timestamp"] - image_timestamp).abs().argsort()[:1]]

print("\nClosest GPS Record:")
print(closest_row)