import cv2
import numpy as np

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "m27"
OUT.mkdir(parents=True, exist_ok=True)


im1 = cv2.imread(str(DATA / "m27" / "frame2.jpg")).astype(np.int16)
im2 = cv2.imread(str(DATA / "m27" / "frame3.jpg")).astype(np.int16)

if im1 is None or im2 is None:
    raise Exception("One of the images not loaded")


diff = (255-np.abs(im2-im1)).astype(np.uint8)


def boost_colors(img, strength=1.2):
    img = img.astype(np.float32)
    img_norm = img / 255.0 # image normalisée dans [0, 1]

    # Accentuer les couleurs en les éloignant du gris 
    mean_color = np.mean(img_norm, axis=2, keepdims=True) # keepdims permet de rester en 3d (pour img_norm - mean_color)

    # boost de toute l'image (dans [0, 1])
    color_boost = (img_norm - mean_color) * strength + mean_color 

    return np.clip(color_boost * 255, 0, 255).astype(np.uint8)


cv2.imwrite(str(OUT / "difference.jpg"), boost_colors(diff, 10.0))
