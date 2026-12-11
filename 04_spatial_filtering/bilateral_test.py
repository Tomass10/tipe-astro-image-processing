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



# sC = np.arange()
# sS = np.arange()


b = cv2.bilateralFilter(image, d=10, sigmaColor=50, sigmaSpace=75) # bilateral
cv2.imwrite(str(OUT / "bilateral_test.jpg"), b)
