import numpy as np
import cv2
from matplotlib import pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"

# Load color image
img = cv2.imread(str(DATA / "galaxy1.jpg"))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB for display with matplotlib

# Get image dimensions
rows, cols, channels = img.shape

# Create stripe noise (vertical pattern across columns)
stripe_row = (np.sin(np.linspace(0, 40 * np.pi, cols)) * 20).astype(np.float32)
stripe_noise = np.tile(stripe_row, (rows, 1))  # Shape: (rows, cols)

# Add stripe noise to each channel
noisy_img = np.empty_like(img, dtype=np.float32)
for i in range(3):  # For R, G, B channels
    noisy_img[:, :, i] = img[:, :, i].astype(np.float32) + stripe_noise

# Clip to valid range and convert back to uint8
noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
# image bruitée sauvegardée dans data/ : elle sert d'entrée aux scripts de 03_frequency_filtering
cv2.imwrite(str(DATA / "galaxy1_stripes.jpg"), cv2.cvtColor(noisy_img, cv2.COLOR_RGB2BGR))
# FFT of the noisy image (on grayscale version just for visualization)
gray_noisy = cv2.cvtColor(noisy_img, cv2.COLOR_RGB2GRAY)
f = np.fft.fft2(gray_noisy)
fshift = np.fft.fftshift(f)
magnitude = np.log(1 + np.abs(fshift))

# Inverse FFT (just for demo; no filtering yet)
f_ishift = np.fft.ifftshift(fshift)
img_back = np.fft.ifft2(f_ishift)
img_back = np.abs(img_back).astype(np.uint8)

# Show results
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1), plt.imshow(img), plt.title('Original Color Image')
plt.subplot(1, 3, 2), plt.imshow(noisy_img), plt.title('Noisy Color Image (Stripes)')
plt.subplot(1, 3, 3), plt.imshow(img_back, cmap='gray'), plt.title('Inverse FFT (Grayscale)')
plt.tight_layout()
plt.show()
