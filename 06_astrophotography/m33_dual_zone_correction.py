import cv2
import numpy as np

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"

def detect_galaxy_mask(img_rgb, threshold_ratio=0.95):
    """Détecte la galaxie brillante au centre via seuillage de luminosité."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (25, 25), 0)

    # Seuillage relatif : on prend les pixels les plus lumineux
    threshold_value = np.max(blurred) * threshold_ratio
    mask = blurred >= threshold_value
    return mask

def correct_color_dual_zones_auto(image_path):
    # Charger et convertir l'image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Générer masque de la galaxie automatiquement
    mask_center = detect_galaxy_mask(img_rgb.astype(np.uint8), threshold_ratio=0.93)
    mask_outer = ~mask_center

    # Extraire les pixels
    galaxy_pixels = img_rgb[mask_center]
    background_pixels = img_rgb[mask_outer]

    # Moyennes des canaux
    mean_galaxy = np.mean(galaxy_pixels, axis=0)
    mean_background = np.mean(background_pixels, axis=0)

    # Cible : équilibre des canaux
    target_galaxy = np.mean(mean_galaxy)
    target_background = np.mean(mean_background)

    gains_galaxy = target_galaxy / (mean_galaxy + 1e-8)
    gains_background = target_background / (mean_background + 1e-8)

    # Appliquer les gains à chaque pixel selon la zone
    corrected = np.zeros_like(img_rgb)
    for c in range(3):
        corrected[:, :, c] = (
            img_rgb[:, :, c] * gains_galaxy[c] * mask_center +
            img_rgb[:, :, c] * gains_background[c] * mask_outer
        )

    # Clamp et retour image finale
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    corrected_bgr = cv2.cvtColor(corrected, cv2.COLOR_RGB2BGR)
    return corrected_bgr, mask_center.astype(np.uint8)*255  # pour visualisation

# --- Exemple d'utilisation ---
image_path = str(DATA / "m33_triangulum.png")
corrected_img, mask = correct_color_dual_zones_auto(image_path)

# Affichage
cv2.imshow("Corrected Image", corrected_img)
cv2.imshow("Detected Galaxy Mask", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()
