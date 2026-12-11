import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Même numéro de formule que dans make_cos_pattern.py -> résultats dans results/cos_patterns/variant_8
VARIANT = 8
OUT = Path(__file__).resolve().parent / "results" / "cos_patterns" / f"variant_{VARIANT}"
OUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(OUT / 'image_cos.png'), cv2.IMREAD_GRAYSCALE) # bonne forme de la matrice
#print(image)

if image is None:
    raise Exception("Image is not loaded")

#  fourier transform (2d fft)
dft = np.fft.fft2(image)
dft_shifted = np.fft.fftshift(dft)

# print(dft_shifted)
# print(dft_shifted.shape)

magnitude_spectrum = np.log(np.abs(dft_shifted)+1) # Amplitude
phase_spectrum = np.angle(dft_shifted)  # Phase

# print(magnitude_spectrum, "\n")
# print(phase_spectrum)


# Affichage
plt.subplot(121), 
plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('Magnitude Spectrum'), plt.axis('off')

plt.subplot(122), plt.imshow(phase_spectrum, cmap='gray')
plt.title('Phase Spectrum'), plt.axis('off')
plt.show()

# get image + scaling
cv2.imwrite(str(OUT / 'mag1x1.jpg'), (magnitude_spectrum / magnitude_spectrum.max() * 255).astype(np.uint8)) # on se ramene dans l'intervalle 0 - 255 pour afficher 
cv2.imwrite(str(OUT / 'phase1x1.jpg'), (phase_spectrum / phase_spectrum.max() * 255).astype(np.uint8))
