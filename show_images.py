import cv2
import rasterio
import matplotlib.pyplot as plt
import os


with rasterio.open("map.tif") as src:
    sat_img = src.read([1, 2, 3])
    sat_img = sat_img.transpose(1, 2, 0)


image_files = sorted(os.listdir("dron_img"))
drone_img = cv2.imread(os.path.join("dron_img", image_files[0]))
drone_img = cv2.cvtColor(drone_img, cv2.COLOR_BGR2RGB)


plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(sat_img)
plt.title("Satellite Map")

plt.subplot(1, 2, 2)
plt.imshow(drone_img)
plt.title("Drone Image")

plt.show()