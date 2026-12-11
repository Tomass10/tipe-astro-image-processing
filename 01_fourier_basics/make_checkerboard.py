import cv2
import numpy as np
import math

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
OUT = Path(__file__).resolve().parent / "results" / "checkerboard"
OUT.mkdir(parents=True, exist_ok=True)

width, height = 20, 20
image = np.zeros((height, width), dtype=np.uint8)
        

for i in range(height):
    for j in range(width):
        if (i+j)%2:
            image[i][j] = 0
        else:
            image[i][j] = 255


cv2.imshow("Image", image)
cv2.imwrite(str(OUT / "checkerboard_20x20.png"), image)
