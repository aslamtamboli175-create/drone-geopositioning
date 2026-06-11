import cv2
import os

image_folder = "dron_img"

files = os.listdir(image_folder)

print("Total Images:", len(files))
print("First 5 Images:", files[:5])

img_path = os.path.join(image_folder, files[0])

img = cv2.imread(img_path)

print("Image Shape:", img.shape)