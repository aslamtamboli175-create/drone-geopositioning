import cv2
import os
import numpy as np
import rasterio
from rasterio.transform import xy
from rasterio.warp import transform
import pandas as pd

image_folder = "dron_img"
patch_folder = "patches"

image_files = sorted(os.listdir(image_folder))
print("Total images:", len(image_files))

sift = cv2.SIFT_create(nfeatures=1200)

flann = cv2.FlannBasedMatcher(
    dict(algorithm=1, trees=5),
    dict(checks=80)
)

patch_data = []

for patch_name in os.listdir(patch_folder):

    patch_path = os.path.join(patch_folder, patch_name)
    patch_img = cv2.imread(patch_path)

    if patch_img is None:
        continue

    patch_gray = cv2.cvtColor(patch_img, cv2.COLOR_BGR2GRAY)
    kp_patch, des_patch = sift.detectAndCompute(patch_gray, None)

    if des_patch is not None:
        patch_data.append((patch_name, kp_patch, des_patch))

print("Loaded patches:", len(patch_data))


def pixel_to_gps(x_pixel, y_pixel):

    with rasterio.open("map.tif") as src:

        x_map, y_map = xy(
            src.transform,
            int(y_pixel),
            int(x_pixel)
        )

        lon, lat = transform(
            src.crs,
            "EPSG:4326",
            [x_map],
            [y_map]
        )

    return lat[0], lon[0]


def find_best_patch(drone_img):

    drone_gray = cv2.cvtColor(drone_img, cv2.COLOR_BGR2GRAY)
    kp_drone, des_drone = sift.detectAndCompute(drone_gray, None)

    if des_drone is None:
        return None

    best_H = None
    best_patch_name = None
    best_score = 0

    for patch_name, kp_patch, des_patch in patch_data:

        matches = flann.knnMatch(des_drone, des_patch, k=2)

        good = []
        for m, n in matches:
            if m.distance < 0.8 * n.distance:
                good.append(m)

        if len(good) < 15:
            continue

        src_pts = np.float32(
            [kp_drone[m.queryIdx].pt for m in good]
        ).reshape(-1, 1, 2)

        dst_pts = np.float32(
            [kp_patch[m.trainIdx].pt for m in good]
        ).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            5.0
        )

        if H is None or mask is None:
            continue

        inliers = int(mask.sum())

        score = inliers / len(good)

        if score > best_score:
            best_score = score
            best_H = H
            best_patch_name = patch_name

    if best_H is None:
        return None

    return best_H, best_patch_name


output = []

for img_name in image_files:

    print("Processing:", img_name)

    img_path = os.path.join(image_folder, img_name)
    drone_img = cv2.imread(img_path)

    if drone_img is None:
        continue

    result = find_best_patch(drone_img)

    if result is None:

        try:
            timestamp = float(img_name.replace(".png", ""))
        except:
            timestamp = len(output)

        if len(output) > 0:
            output.append([
                timestamp,
                output[-1][1],
                output[-1][2]
            ])
            print("FAILED -> Using previous GPS")

        continue

    H, patch_name = result
    h, w = drone_img.shape[:2]

    center = np.array([[[w / 2, h / 2]]], dtype=np.float32)

    projected = cv2.perspectiveTransform(center, H)

    patch_x = projected[0][0][0]
    patch_y = projected[0][0][1]

    parts = patch_name.replace(".png", "").split("_")

    offset_y = int(parts[1])
    offset_x = int(parts[2])

    map_x = offset_x + patch_x
    map_y = offset_y + patch_y

    lat, lon = pixel_to_gps(map_x, map_y)

    try:
        timestamp = float(img_name.replace(".png", ""))
    except:
        timestamp = len(output)

    output.append([timestamp, lat, lon])

    print(len(output), "->", lat, lon)


df = pd.DataFrame(output, columns=["timestamp", "latitude", "longitude"])
df.to_csv("test_output.csv", index=False)

print("DONE")
print("Saved test_output.csv")
print("Total:", len(output))