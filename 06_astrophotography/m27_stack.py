import numpy as np
import cv2
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "m27"
OUT.mkdir(parents=True, exist_ok=True)


"""
# # Version sans alignement des images 
# cv2.imwrite(str(OUT / "merged.jpg"), merged)
# gray = [cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for img in images]

# diff = gray[0] - gray[1]
# plt.imshow(diff, cmap='seismic', vmin=-np.max(diff), vmax=np.max(diff))
# plt.title('Difference between img1 and img2')
# plt.axis('off')

# plt.savefig(str(OUT / "fig.png"), bbox_inches='tight')
"""

# On suppose que le décalage entre les images est une translation
images = []

for i in range(1, 6):
    images.append(cv2.imread(str(DATA / "m27" / f"frame{i}.jpg")).astype(np.uint16))

h, w, _ = images[0].shape
merged = np.clip(np.mean(images, axis=0), 0, 255).astype(np.uint8)


images_color = images

# Conversion en float32
images_color = [img.astype(np.float32) for img in images_color]

# Image de référence (en couleur et en gris)
ref_color = images_color[0]
ref_gray = cv2.cvtColor(ref_color, cv2.COLOR_BGR2GRAY).astype(np.float32)

aligned_images = [ref_color]

# Alignement des autres images
for i in range(1, len(images_color)):
    gray = cv2.cvtColor(images_color[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
    shift, response = cv2.phaseCorrelate(ref_gray, gray)
    dx, dy = shift
    print(f"Image 0 → {i}: shift = {shift}, response = {response}")

    # Matrice de transformation
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    
    # Application du shift à l'image couleur
    aligned = cv2.warpAffine(images_color[i], M, (ref_color.shape[1], ref_color.shape[0]), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    aligned_images.append(aligned)

# Moyenne des images alignées (en couleur)
stack = np.mean(aligned_images, axis=0)
stack_clipped = np.clip(stack, 0, 255).astype(np.uint8)

# Sauvegarde
cv2.imwrite(str(OUT / "aligned_stack_color.jpg"), stack_clipped)
