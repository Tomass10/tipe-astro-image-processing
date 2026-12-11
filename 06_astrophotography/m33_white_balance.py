import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "m33"
OUT.mkdir(parents=True, exist_ok=True)


# NB : triangulumRaw.jpg n'est pas inclus dans le dépôt (on peut tester avec results/m33/triang_alt.png)
img_alt = cv2.imread(str(DATA / 'triangulumRaw.jpg'))
if img_alt is None:
    raise Exception("Image not loaded")


def gray_world(img):
    img = img.astype(np.float32)
    mean_channels = img.mean(axis=(0, 1))
    # print(mean_channels)
    mean_gray = mean_channels.mean() # the mean of each color channel is scaled to the overall mean of channels. 
                                     # So all fields (RGB) of pixels are multiplied by the scalar (different for R, G, B)
    scale = mean_gray / mean_channels

    print(scale)
    img *= scale
    return np.clip(img, 0, 255).astype(np.uint8)


def white_patch(img):
    img = img.astype(np.float32)
    max_channels = img.max(axis=(0, 1))
    max_val = max_channels.max()
    scale = max_val / max_channels
    img *= scale
    return np.clip(img, 0, 255).astype(np.uint8)


def inverse_correction(img):
    img = img.astype(np.float32) / 255.0
    R, G, B = cv2.split(img)

    # tentative d'inversion grossière
    R /= (0.9 - 0.2 * R + 1e-5)
    B /= (0.7 - 0.3 * B + 1e-5)

    return np.clip(cv2.merge([R, G, B]) * 255, 0, 255).astype(np.uint8)

img_calib1 = gray_world(img_alt)
img_calib2 = white_patch(img_alt)
img_calib3 = inverse_correction(img_alt)

# cv2.imwrite(str(OUT / "triang_calib_gw.png"), img_calib1)
# cv2.imwrite(str(OUT / "triang_calib_wp.png"), img_calib2)
cv2.imwrite(str(OUT / "triang_calib_inverse.png"), img_calib3)
