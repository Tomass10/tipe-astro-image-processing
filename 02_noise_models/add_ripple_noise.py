import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"

# === 1. Load color image ===
img = cv2.imread(str(DATA / 'galaxy1.jpg'))  # Replace with your image file
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB
img_float = img.astype(np.float32)

# === 2. Create ripple (moiré) pattern ===
rows, cols = img.shape[:2]
Y, X = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')

# Parameters for ripple pattern
ripple_frequency = 8  # Smaller = wider rings
r = np.sqrt((X - cols // 2) ** 2 + (Y - rows // 2) ** 2)
ripple_pattern = 20 * np.sin(2 * np.pi * r / ripple_frequency)

# === 3. Add to each color channel (can limit to one if preferred) ===
noisy_img = img_float.copy()
for c in range(3):  # Apply ripple to R, G, B
    noisy_img[:, :, c] += ripple_pattern

# Clip to [0, 255] and convert to uint8
noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)

# === 4. Display original and noisy images ===
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(noisy_img)
plt.title("Image with Ripple (Moiré) Noise")
plt.axis('off')

plt.tight_layout()
plt.show()
