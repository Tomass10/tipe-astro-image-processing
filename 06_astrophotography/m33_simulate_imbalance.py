import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "m33"
OUT.mkdir(parents=True, exist_ok=True)

# Charger l'image originale
img = cv2.imread(str(DATA / "m33_triangulum.png"))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Fonction de déséquilibre chromatique
def simulate_color_imbalance(img, r_factor=1.3, g_factor=1.0, b_factor=0.6):
    img_float = img.astype(np.float32)
    img_float[..., 0] *= b_factor  # Blue
    img_float[..., 1] *= g_factor  # Green
    img_float[..., 2] *= r_factor  # Red
    return np.clip(img_float, 0, 255).astype(np.uint8)


def simulate_non_linear_imbalance(img):
    img = img.astype(np.float32) / 255.0
    R, G, B = cv2.split(img)

    # Atténuation dépendant de l’intensité
    R *= 0.9  # plus sombre => plus atténué
    G *= 0.95
    B *= 0.7 + 0.3 * B / 255

    return np.clip(cv2.merge([R, G, B]) * 255, 0, 255).astype(np.uint8)


# Créer l'image altérée
# img_alt = simulate_color_imbalance(img, 0.95, 0.85, 0.6)
img_alt = simulate_non_linear_imbalance(img)


# Affichage
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Image d'origine")
plt.imshow(img)

plt.subplot(1, 2, 2)
plt.title("Image altérée (déséquilibrée)")
plt.imshow(img_alt)
plt.tight_layout()
plt.show()

img_alt = cv2.cvtColor(img_alt, cv2.COLOR_RGB2BGR)
cv2.imwrite(str(OUT / "triang_alt_non_linear.png"), img_alt)
