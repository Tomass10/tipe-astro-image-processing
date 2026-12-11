import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "m27"
OUT.mkdir(parents=True, exist_ok=True)


def remove_background_soft(img, fond_img, strength=1.0):
    img = img.astype(np.float32)
    fond = fond_img.astype(np.float32)

    # Moyenne RGB du fond
    mean_fond = np.mean(fond.reshape(-1, 3), axis=0)

    # Créer un masque basé sur l’intensité (fond = faible luminosité)
    gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    norm = cv2.normalize(gray, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    # Masque inverse de luminosité (1 = fond, 0 = objets)
    mask = 1.0 - norm
    mask = cv2.GaussianBlur(mask, (101, 101), 0)  # flou pour transitions douces
    mask = np.expand_dims(mask, axis=2)

    # Appliquer soustraction pondérée
    correction = mean_fond * strength * mask
    corrected = img - correction
    corrected = np.clip(corrected, 0, 255)

    return corrected.astype(np.uint8), mask.squeeze()



def enhance_contrast(img, mask, strength=1.2):
    """
    Renforce le contraste dans les zones brillantes en évitant le fond.
    `mask` doit être l'inverse du fond (1 = objets, 0 = fond)
    """
    img = img.astype(np.float32)
    img_norm = img / 255.0

    # Renforcement par écart à la moyenne locale
    mean_intensity = np.mean(img_norm, axis=(0, 1), keepdims=True)
    contrast_boost = (img_norm - mean_intensity) * strength + mean_intensity

    # Appliquer le renforcement uniquement dans les zones d’objet
    mask_3d = np.expand_dims(mask, axis=2)
    img_boosted = img_norm * (1 - mask_3d) + contrast_boost * mask_3d

    return np.clip(img_boosted * 255, 0, 255).astype(np.uint8)


def sharpen_image(img, mask, alpha=1.5):
    """
    Applique un rehaussement des contours (sharpening) sur les objets uniquement.
    `alpha` contrôle l'intensité (entre 1.0 et 2.0 en général).
    """
    img = img.astype(np.float32)
    
    # Filtre de sharpening de base
    kernel = np.array([[0, -1,  0],
                       [-1, 5, -1],
                       [0, -1,  0]], dtype=np.float32)

    sharpened = cv2.filter2D(img, -1, kernel)

    # Appliquer uniquement sur les objets
    mask_3d = np.expand_dims(mask, axis=2)
    blended = img * (1 - mask_3d) + sharpened * mask_3d

    return np.clip(blended, 0, 255).astype(np.uint8)




# Étape 1 : corriger le fond
# NB : m27im.jpg et fond_unif.jpg (première version de l'empilement et échantillon de fond) ne sont pas inclus dans le dépôt
img = cv2.cvtColor(cv2.imread(str(OUT / "m27im.jpg")), cv2.COLOR_BGR2RGB)
fond = cv2.cvtColor(cv2.imread(str(OUT / "fond_unif.jpg")), cv2.COLOR_BGR2RGB)

img_corr, mask_fond = remove_background_soft(img, fond, strength=1.0)

# Étape 2 : renforcer le contraste
mask_objets = 1 - mask_fond  # objets = 1, fond = 0
img_final = enhance_contrast(img_corr, mask_objets, strength=1.3)


# Étape 3 : sharpening
img_sharp = sharpen_image(img_final, mask_objets, alpha=1.4)


# Affichage
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.imshow(img)
plt.title("Originale")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(img_corr)
plt.title("Fond atténué")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(img_final)
plt.title("M27 mise en valeur")
plt.axis("off")
plt.show()

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(img_final)
plt.title("Avant Sharpening")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(img_sharp)
plt.title("Final (Contraste + Sharpening)")
plt.axis("off")
# plt.show()

cv2.imwrite(str(OUT / "remove_fond_soft.jpg"), cv2.cvtColor(img_corr, cv2.COLOR_RGB2BGR)) # intermediaire (sans contraste)
# cv2.imwrite(str(OUT / "avec_contraste.jpg"), cv2.cvtColor(img_final, cv2.COLOR_RGB2BGR))
# cv2.imwrite(str(OUT / "avec_sharp.jpg"), cv2.cvtColor(img_sharp, cv2.COLOR_RGB2BGR))
