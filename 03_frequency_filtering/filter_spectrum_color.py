# FFT -> filtrage du spectre amplitude -> IFFT
# COULEUR
# reprise du code fft_grayscale.py mais sans cv2.IMREAD_GRAYSCALE en paramètres de cv2.imread
# et ajout du filtrage dans le domaine fréquentiel par convolution 
# (pas nécessaire de prendre log du spectre de l'amplitude car on ne l'affiche pas dans ce code)

import numpy as np
import cv2

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "kernel_tests"
OUT.mkdir(parents=True, exist_ok=True)


image = cv2.imread(str(DATA / "galaxy1.jpg"))

if image is None:
    raise Exception("Image is not loaded")


# FFT (2d)
dft = np.fft.fft2(image)
dft_shifted = np.fft.fftshift(dft)

mag = np.log(np.abs(dft_shifted) + 1) # Amplitude
phase = np.angle(dft_shifted)  # Phase

### FILTRAGE

gauss_kernel = 1/16 * np.array([[1, 2, 1],
                                [2, 4, 2],
                                [1, 2, 1]])

sharpen =  np.array([[0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]])

blur = 1/9*np.array([[1, 1, 1],
                [1, 1, 1],
                [1, 1, 1]])

ridge = np.array([[0, -1, 0],
                [-1, 4, -1],
                [0, -1, 0]])


mag = cv2.filter2D(src=mag, ddepth=-1, kernel=gauss_kernel) # ajuster la matice de convolution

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

cv2.imwrite(str(OUT / "img_reconstructed_color.jpg"), image_reconstructed.astype(np.uint8))
