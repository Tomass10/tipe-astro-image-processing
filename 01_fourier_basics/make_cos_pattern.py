import cv2
import numpy as np
import math

from pathlib import Path

# Formule active dans la boucle : #8 -> résultats dans results/cos_patterns/variant_8
VARIANT = 8
OUT = Path(__file__).resolve().parent / "results" / "cos_patterns" / f"variant_{VARIANT}"
OUT.mkdir(parents=True, exist_ok=True)

# 128(cos(2*pi*r) + 1)
width, height = 1500, 1500
centre_x, centre_y = width // 2, height // 2
image = np.zeros((height, width), dtype=np.uint8)


def restrict(val, minval, maxval):
    if val < minval: return minval
    if val > maxval: return maxval
    return val
        

for y in range(height):
    for x in range(width):
        r = ((x - centre_x) ** 2 + (y - centre_y) ** 2)**0.5
        theta = math.atan(y/(x+1))
        # image[y, x] = int(128*(math.cos(2 * math.pi * r)+1)-1) #1
        # image[y, x] = int(128*(restrict(math.cos(2 * math.pi * r) + math.sin(2 * math.pi * r), 0, 2))) #2
        # image[y, x] = restrict(, 0, 255)
        # image[y, x] = int((128*(math.cos(theta)+1)-1)) #3
        # image[y, x] = int((128*(math.cos(2*np.pi*r)+1)-1)) #4
        # image[y, x] = restrict(int((128*(math.cos(2*np.pi*r)+1))), 0, 255) #5
        # image[y, x] = restrict(int((128*(math.cos(r)+1))), 0, 255) #6
        # image[x, y] = restrict(int((128*(math.cos(100*theta/(r+1))+1))), 0, 255) #7
        image[x, y] = restrict(int((128*(2*np.pi*math.cos(np.pi*theta*r)+1))), 0, 255) #8


cv2.imshow("Image", image)
cv2.imwrite(str(OUT / "image_cos.png"), image)
