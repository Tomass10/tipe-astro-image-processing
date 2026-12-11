import cv2
import numpy as np

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(DATA / 'galaxy_fft_filtered.jpg'))

if image is None:
    raise Exception("Image not loaded")

h, w, ch = image.shape


GaussianBlur = np.array([[1, 2, 1],
                    [2, 4, 2],
                    [1, 2, 1]]) / 16


filtered_image = np.zeros_like(image)
# print(filtered_image)

padded_image = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE) 
'''
for y in range(1, h+1):
    for x in range(1, w+1):
        for c in range(ch):  #BGR
            region = padded_image[y-1:y+2, x-1:x+2, c]
        
            filtered_value = np.sum(region * GaussianBlur)
            filtered_image[y-1, x-1, c] = np.clip(filtered_value, 0, 255)

cv2.imwrite(str(OUT / 'gaussian_filtered.jpg'), filtered_image)
'''

cv_filtered_gauss = cv2.GaussianBlur(padded_image, (3, 3), 0)
cv_filtered_gauss = cv2.GaussianBlur(padded_image, (5, 5), 0)


# cv2.imwrite(str(OUT / 'cv_filtered_gauss.jpg'), cv_filtered_gauss)


g = cv2.GaussianBlur(image, (11, 11), 1) # gaussian
m = cv2.medianBlur(image, 5) # median
b = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=10) # bilateral

# cv2.imwrite(str(OUT / 'gaussian_filtered.jpg'), g)
# cv2.imwrite(str(OUT / 'median_filtered.jpg'), m)
cv2.imwrite(str(OUT / 'bilateral_filtered.jpg'), b)
