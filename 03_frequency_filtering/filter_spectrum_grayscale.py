# COMME FFT GRAYSCALE + FILTRAGE DU SPECTRE D'AMPLITUDE

import cv2
import numpy as np
import random

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

# (1) FFT
image = cv2.imread(str(DATA / 'galaxy1_stripes.jpg'), cv2.IMREAD_GRAYSCALE) # bonne forme de la matrice

if image is None:
    raise Exception("Image is not loaded")

# fourier transform (2d fft)
dft = np.fft.fft2(image)
dft_shifted = np.fft.fftshift(dft)

mag = np.log(np.abs(dft_shifted) + 1) # Amplitude
phase = np.angle(dft_shifted)  # Phase

### FILTRAGE

gauss_kernel = 1/16 * np.array([[1, 2, 1],
                                [2, 4, 2],
                                [1, 2, 1]])
sharpen = np.array([[0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]])


mag = cv2.filter2D(src=mag, ddepth=-1, kernel=sharpen)


###


# Conversion en nombres complexes
Re = np.cos(phase)
Im = np.sin(phase)
complex_spectrum = (np.exp(mag)-1) * (Re + 1j * Im)

# shift back to original
dft_shifted_back = np.fft.ifftshift(complex_spectrum)
image_reconstructed = np.fft.ifft2(dft_shifted_back)

# amplitude
image_reconstructed = np.abs(image_reconstructed)
image_reconstructed = cv2.normalize(image_reconstructed, None, 0, 255, cv2.NORM_MINMAX)
# print(image_reconstructed)

cv2.imwrite(str(OUT / "img_reconstructed_filtered.jpg"), image_reconstructed.astype(np.uint8))
