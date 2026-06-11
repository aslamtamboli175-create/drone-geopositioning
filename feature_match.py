import cv2
import rasterio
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


index_params = dict(algorithm=1, trees=5)
search_params = dict(checks=50)

flann = cv2.FlannBasedMatcher(index_params, search_params)

matches = flann.knnMatch(des_drone, des_sat, k=2)

good_matches = []

for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good_matches.append(m)

print("Total Matches:", len(matches))
print("Good Matches:", len(good_matches))