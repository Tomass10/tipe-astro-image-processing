import cv2
import numpy as np
import math

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
OUT = Path(__file__).resolve().parent / "results" / "checkerboard"
OUT.mkdir(parents=True, exist_ok=True)

width, height = 20, 20
image = np.zeros((height, width, 3), dtype=np.uint8)
        

for i in range(height):
    for j in range(width):
        for k in range(3):
            if (i+j)%2:
                image[i][j][k] = 50 if k==0 else 200
            else:
                image[i][j][k] = 80*k


cv2.imwrite(str(OUT / "checkerboard_color_20x20.png"), image)
