'''
FFT de l'image en GRAYSCALE avec sauvegarde des spectres (amplitude + phase) sans filtrage
reconstruction de l'image à l'aide des spectres 

Image -> FFT -> FFTSHIFT (complexe) -> MAG, PHASE (reel) -> REDIMENSIONNEMENT DANS [0, 255] -> IMAGES SPECTRES
IMAGES SPECTRES -> REDIMENSIONNEMENT -> MAG, PHASE (reel) -> SPECTRE COMPLEXE -> IFFTSHIFT -> IFFT -> Image
'''

import cv2
import numpy as np

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "circular_masks"
OUT.mkdir(parents=True, exist_ok=True)

''' (1) FFT '''
image = cv2.imread(str(DATA / 'galaxy1.jpg'), cv2.IMREAD_GRAYSCALE) # en noir et blanc

if image is None:
    raise Exception("Image is not loaded")

# tranformée de fourier (2d)
dft = np.fft.fft2(image)
dft_shifted = np.fft.fftshift(dft)

magnitude_spectrum = np.log(np.abs(dft_shifted) + 1) # Amplitude
phase_spectrum = np.angle(dft_shifted)  # Phase

# Variables globales (utiles dans la FFT inverse)
mag_max = magnitude_spectrum.max()

# on se ramene dans l'intervalle [0, 255] pour afficher 
mag_rs = (magnitude_spectrum / mag_max * 255).astype(np.uint8)




def create_circular_mask(h, w, r):
    center_x, center_y = w // 2, h // 2  # Center of frequency domain
    Y, X = np.ogrid[:h, :w]
    # print(Y)
    # print(X+Y)
    dist_from_center = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
    
    mask = dist_from_center <= r
    mask[center_y, center_x] = 0

    cv2.imwrite(str(OUT / f"mask{r}.jpg"), np.clip(mask*mag_rs, 0, 255))
    return mask

h, w= image.shape

l = [300]
for i in l:
    create_circular_mask(h, w, i)
