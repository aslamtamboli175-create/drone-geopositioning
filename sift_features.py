import cv2
import rasterio
import matplotlib.pyplot as plt
import os


with rasterio.open("map.tif") as src:
    sat_img = src.read([1, 2, 3])
    sat_img = sat_img.transpose(1, 2, 0)


sat_img = cv2.resize(sat_img, (1000, 1000))

sat_gray = cv2.cvtColor(sat_img, cv2.COLOR_RGB2GRAY)


image_files = sorted(os.listdir("dron_img"))
drone_img = cv2.imread(os.path.join("dron_img", image_files[0]))

drone_gray = cv2.cvtColor(drone_img, cv2.COLOR_BGR2GRAY)


sift = cv2.SIFT_create(nfeatures=1000)

kp_sat, des_sat = sift.detectAndCompute(sat_gray, None)
kp_drone, des_drone = sift.detectAndCompute(drone_gray, None)

print("Satellite Keypoints:", len(kp_sat))
print("Drone Keypoints:", len(kp_drone))

img_kp = cv2.drawKeypoints(
    drone_img,
    kp_drone,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(img_kp, cv2.COLOR_BGR2RGB))
plt.title("Drone Image SIFT Keypoints")
plt.show()