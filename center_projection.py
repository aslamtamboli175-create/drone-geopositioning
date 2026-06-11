import cv2
import os
import numpy as np

image_files = sorted(os.listdir("dron_img"))
drone_img = cv2.imread(os.path.join("dron_img", image_files[0]))
drone_gray = cv2.cvtColor(drone_img, cv2.COLOR_BGR2GRAY)

patch_img = cv2.imread("patches/patch_0_3072.png")
patch_gray = cv2.cvtColor(patch_img, cv2.COLOR_BGR2GRAY)

sift = cv2.SIFT_create(nfeatures=500)

kp_drone, des_drone = sift.detectAndCompute(drone_gray, None)
kp_patch, des_patch = sift.detectAndCompute(patch_gray, None)

if des_drone is None or des_patch is None:
    print("Descriptors not found")
    exit()

flann = cv2.FlannBasedMatcher(
    dict(algorithm=1, trees=5),
    dict(checks=50)
)

matches = flann.knnMatch(des_drone, des_patch, k=2)

good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append(m)


if len(good) < 4:
    print("Not enough matches for Homography")
    exit()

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

if H is None:
    print("Homography failed")
    exit()

center = np.array([[[640, 360]]], dtype=np.float32)

projected = cv2.perspectiveTransform(center, H)

print("Projected Center Pixel:")
print(projected)