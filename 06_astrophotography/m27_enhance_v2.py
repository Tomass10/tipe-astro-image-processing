import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
OUT = Path(__file__).resolve().parent / "results" / "m27"
OUT.mkdir(parents=True, exist_ok=True)



def balance_rgb_channels(img, r_factor=1.2, g_factor=1.0, b_factor=0.9):
    """
    On rehausse le rouge et baisse le bleu pour compenser le décalage des couleurs
    dues à la caméra (non obligatoire)
    """
    img = img.astype(np.float32)
    balanced = np.zeros_like(img)

    balanced[..., 0] = img[..., 0] * r_factor  # R
    balanced[..., 1] = img[..., 1] * g_factor  # G
    balanced[..., 2] = img[..., 2] * b_factor  # B

    return np.clip(balanced, 0, 255).astype(np.uint8)


def remove_background_soft(img, region_uniform, strength=1.0):
    img = img.astype(np.float32)
    # Extraire le fond
    fond = img[region_uniform[0]:region_uniform[1], region_uniform[2]:region_uniform[3]].astype(np.float32)

    # Moyenne RGB du fond
    mean_fond = np.mean(fond, axis=(0, 1))
    cv2.imwrite(str(OUT / "mean_fond.jpg"),cv2.cvtColor(mean_fond.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2BGR))

    # Créer un masque basé sur l’intensité (fond = faible luminosité)
    gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    norm = cv2.normalize(gray, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F) # np.float32

    mask = 1.0 - norm
    # Masque inverse de luminosité (1 ~ fond, 0 ~ objets)
    mask = cv2.GaussianBlur(mask, (101, 101), 0)  # flou pour transitions douces

    # print(mask.shape) # (H, W)
    mask = np.expand_dims(mask, axis=2) # pour pouvoir faire "img - mask"
    # print(img.shape - mask.shape) #  -> (H, W, 3) - (H, W, 1)

    # Appliquer la soustraction pondérée
        # mean_fond -> la valeur à retirer
        # strength -> soustraction +/- renforcée
        # mask -> pondération, a quel point le pixel est-il affecté
            # -> 1 où il faut retirer completement
            # -> 0 où il ne faut pas retirer
    correction = mean_fond * strength * mask
    corrected = img - correction
    corrected = np.clip(corrected, 0, 255)

    return corrected.astype(np.uint8), mask.squeeze()


def build_nebula_mask(img, region_nebula, blue_sample, pink_sample, threshold=30):
    """
    Crée un masque basé sur la proximité aux couleurs de la nébuleuse (bleu et rose) dans l'image
    """
    # Extraire les zones
    region = img[region_nebula[0]:region_nebula[1], region_nebula[2]:region_nebula[3]]
    blue_band = img[blue_sample[0]:blue_sample[1], blue_sample[2]:blue_sample[3]]
    pink_band = img[pink_sample[0]:pink_sample[1], pink_sample[2]:pink_sample[3]]

    # Calculer les moyennes de couleur
    mean_blue = np.mean(blue_band, axis=(0, 1))
    mean_pink = np.mean(pink_band, axis=(0, 1))

    # Distance euclidienne en couleur
    dist_to_blue = np.linalg.norm(region - mean_blue, axis=2)
    dist_to_pink = np.linalg.norm(region - mean_pink, axis=2)

    # Seuils de proximité (pixels dont la couleur est proche des teintes de blue_band et pink_band)
    mask = ((dist_to_blue < threshold) | (dist_to_pink < threshold)).astype(np.float32)

    # Flou gaussien pour lisser les bords du masque
    mask_blur = cv2.GaussianBlur(mask, (31, 31), 0)

    # Remettre le masque dans l'image complète
    full_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
    full_mask[region_nebula[0]:region_nebula[1], region_nebula[2]:region_nebula[3]] = mask_blur

    return full_mask



def boost_nebula_colors(img, nebula_mask, strength=1.2):
    """
    Sature les couleurs de la nébuleuse (bleu et rose) pour qu’elle ressorte mieux sur le fond
    """
    img = img.astype(np.float32)
    img_norm = img / 255.0 # image normalisée dans [0, 1]

    # Accentuer les couleurs en les éloignant du gris 
    mean_color = np.mean(img_norm, axis=2, keepdims=True) # keepdims permet de rester en 3d (pour img_norm - mean_color)

    # boost de toute l'image (dans [0, 1])
    color_boost = (img_norm - mean_color) * strength + mean_color 

    # Appliquer le boost uniquement dans la nébuleuse
    mask_3d = np.expand_dims(nebula_mask, axis=2)
    boosted = img_norm * (1 - mask_3d) + color_boost * mask_3d

    return np.clip(boosted * 255, 0, 255).astype(np.uint8)



def enhance_contrast(img, mask, strength=1.2):
    """
    Renforce le contraste dans les zones luminseuses
    mask doit être l'inverse du fond (i.e. objets ~ 1, fond ~ 0)
    Quasiment la même fonction que boost_nebula_colors (ce n'est plus la couleur, mais la luminosité)
    """
    img = img.astype(np.float32)
    img_norm = img / 255.0 # image normalisée dans [0, 1]

    # Renforcement par écart à la moyenne locale
    mean_intensity = np.mean(img_norm, axis=(0, 1), keepdims=True)
    contrast_boost = (img_norm - mean_intensity) * strength + mean_intensity

    # Appliquer le renforcement uniquement dans les zones d’objets
    mask_3d = np.expand_dims(mask, axis=2)
    img_boosted = img_norm * (1 - mask_3d) + contrast_boost * mask_3d

    return np.clip(img_boosted * 255, 0, 255).astype(np.uint8)


# -----------------------------------------------

# Paramètres (y1, y2, x1, x2)
region_nebula = (1562, 1787, 2450, 2706) 
region_uniform = (70, 100, 60, 100)
blue_patch = (1655, 1715, 2523, 2567)
pink_patch = (1700, 1718, 2520, 2530)


# image empilée produite par m27_stack.py
img = cv2.cvtColor(cv2.imread(str(OUT / "aligned_stack_color.jpg")), cv2.COLOR_BGR2RGB)

# Rehaussement du canal R et baisse du canal B (non obligatoire)
# img_balanced = balance_rgb_channels(img, r_factor=1.1, g_factor=1.0, b_factor=0.9)


# Correction du fond + construction des masques
img_corr, mask_fond = remove_background_soft(img, region_uniform, strength=1.0)
nebula_mask = build_nebula_mask(img, region_nebula, blue_patch, pink_patch, threshold=30)
mask_objets = 1 - mask_fond  # objets = 1, fond = 0

# Saturation de la nébuleuse
img_boosted_nebula = boost_nebula_colors(img_corr, nebula_mask, 1.7)

# Augmentation du constraste sur tous les objets
img_final = enhance_contrast(img_boosted_nebula, mask_objets, strength=2.0)



# --------------- Affichage ------------------ #
 


# Masque du fond
plt.figure()
plt.imshow(mask_fond, cmap='hot') 
plt.colorbar()
plt.title("Masque du fond")
plt.axis("off")
plt.tight_layout()
# plt.show()
plt.savefig(str(OUT / "masque_fond.jpg"), dpi = 200)

# Masque de la nébuleuse
plt.figure()
plt.imshow(nebula_mask, cmap='hot')
plt.colorbar()
plt.title("Masque de la nébuleuse")
plt.axis("off")
plt.tight_layout()
# plt.show()
plt.savefig(str(OUT / "masque_nebuleuse.jpg"), dpi = 200)


# Sauvegarde et affichage des images
# cv2.imshow("Originale", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
# cv2.imshow("Calibration des canaux", cv2.cvtColor(img_balanced, cv2.COLOR_RGB2BGR))
# cv2.imshow("Fond atténué", cv2.cvtColor(img_corr, cv2.COLOR_RGB2BGR))
# cv2.imshow("M27 mise en valeur", cv2.cvtColor(img_final, cv2.COLOR_RGB2BGR))
# cv2.waitKey()
# cv2.destroyAllWindows


# cv2.imwrite(str(OUT / "fond_attenue.jpg"), cv2.cvtColor(img_corr, cv2.COLOR_RGB2BGR))
# cv2.imwrite(str(OUT / "saturee.jpg"), cv2.cvtColor(img_boosted_nebula, cv2.COLOR_RGB2BGR))
# cv2.imwrite(str(OUT / "avec_contraste.jpg"), cv2.cvtColor(img_final, cv2.COLOR_RGB2BGR))


# ------------------------------------------- #
