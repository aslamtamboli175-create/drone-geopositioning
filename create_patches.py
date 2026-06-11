import rasterio
import cv2
import os

PATCH_SIZE = 512

os.makedirs("patches", exist_ok=True)

with rasterio.open("map.tif") as src:
    img = src.read([1, 2, 3])
    img = img.transpose(1, 2, 0)

count = 0

for y in range(0, img.shape[0] - PATCH_SIZE, PATCH_SIZE):
    for x in range(0, img.shape[1] - PATCH_SIZE, PATCH_SIZE):

        patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]

        filename = f"patch_{x}_{y}.png"

        cv2.imwrite(
            os.path.join("patches", filename),
            cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
        )

        count += 1

print("Total patches:", count)