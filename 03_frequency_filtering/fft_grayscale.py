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
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

''' (1) FFT '''
image = cv2.imread(str(DATA / 'galaxy1_stripes.jpg'), cv2.IMREAD_GRAYSCALE) # en noir et blanc

if image is None:
    raise Exception("Image is not loaded")

# tranformée de fourier (2d)
dft = np.fft.fft2(image)
dft_shifted = np.fft.fftshift(dft)

magnitude_spectrum = np.log(np.abs(dft_shifted) + 1) # Amplitude
phase_spectrum = np.angle(dft_shifted)  # Phase

# Variables globales (utiles dans la FFT inverse)
mag_max = magnitude_spectrum.max()
phase_max = phase_spectrum.max()
phase_min = phase_spectrum.min()

# on se ramene dans l'intervalle [0, 255] pour afficher 
mag_rs = (magnitude_spectrum / mag_max * 255).astype(np.uint8)

# la phase peut etre negative 
phase_rs = ((phase_spectrum - phase_min) / (phase_max - phase_min) * 255).astype(np.uint8)

h, w = image.shape
# mag_rs[h//2, w//2-20] = 0
# mag_rs[h//2, w//2+20] = 0

# sauvegarde des spectres
cv2.imwrite(str(OUT / 'amplitude.jpg'), mag_rs)
cv2.imwrite(str(OUT / 'phase.jpg'), phase_rs)

#
# ICI on peut faire un filtrage des fréquences ()
#


''' (2) IFFT (reconstrcution de l'image à partir de amplitude.jpg et phase.jpg) '''

# amplitudes et phases dans [0, 255]
img_mag = cv2.imread(str(OUT / 'amplitude.jpg'), cv2.IMREAD_GRAYSCALE)
img_phase = cv2.imread(str(OUT / 'phase.jpg'), cv2.IMREAD_GRAYSCALE)

# amplitudes et phases
mag = (img_mag.astype(np.float32) * mag_max) / 255.0 
phase = (img_phase.astype(np.float32) * (phase_max - phase_min)) / 255.0 + phase_min

# Conversion en nombres complexes
Re = np.cos(phase)
Im = np.sin(phase)
complex_spectrum = (np.exp(mag)-1) * (Re + 1j * Im)

# reconstruction de l'image
dft_shifted_back = np.fft.ifftshift(complex_spectrum)
image_reconstructed = np.fft.ifft2(dft_shifted_back)

# amplitude
image_reconstructed = np.abs(image_reconstructed)

# sauvegarde de l'image
cv2.imwrite(str(OUT / "img_reconstructed.jpg"), image_reconstructed.astype(np.uint8))
