import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
OUT = Path(__file__).resolve().parent / "results" / "m27"
OUT.mkdir(parents=True, exist_ok=True)

# TODO : il y a une erreur quelque part (reprendre le code de m27_enhance_v2.py en gardant les commentaires d'ici)
def remove_background_soft(img, region_uniform, strength=1.0):
    img = img.astype(np.float32)
    fond = img[region_uniform[0]:region_uniform[1], region_uniform[2]:region_uniform[3]].astype(np.float32)
    # Moyenne RGB du fond
    mean_fond = np.mean(fond)

    # Créer un masque basé sur l’intensité (fond = faible luminosité)
    gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    norm = cv2.normalize(gray, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    # Masque inverse de luminosité (1 = fond, 0 = objets)
    mask = 1.0 - norm
    mask = cv2.GaussianBlur(mask, (101, 101), 0)  # flou pour transitions douces

    # print(mask.shape) # (H, W)
    mask = np.expand_dims(mask, axis=2) # pour pouvoir faire img - mask
    # print(img.shape, mask.shape) #  -> (H, W, 3) - (H, W, 1)


    # Appliquer soustraction pondérée
        # mean_fond -> la valeur à retirer
        # strength -> soustraction +/- aggressive
        # mask -> pondération, a quel point le pixel est-il affecté
            # -> 1 où il faut retirer completement
            # -> 0 où il ne faut pas retirer
    correction = mean_fond * strength * mask
    corrected = img - correction
    corrected = np.clip(corrected, 0, 255)


    return corrected.astype(np.uint8), mask.squeeze()


def build_nebula_mask(img, region_full, blue_sample, pink_sample, threshold=30):
    """
    Crée un masque basé sur la proximité aux couleurs typiques (bleu et rose) dans l'image.
    """
    
    region = img[region_full[0]:region_full[1], region_full[2]:region_full[3]]
    blue_band = img[blue_sample[0]:blue_sample[1], blue_sample[2]:blue_sample[3]]
    pink_band = img[pink_sample[0]:pink_sample[1], pink_sample[2]:pink_sample[3]]

    # Calculer les moyennes de couleur (en float pour précision)
    mean_blue = np.mean(blue_band, axis=(0, 1))
    mean_pink = np.mean(pink_band, axis=(0, 1))

    # Distance euclidienne en couleur
    dist_to_blue = np.linalg.norm(region - mean_blue, axis=2)
    dist_to_pink = np.linalg.norm(region - mean_pink, axis=2)

    # Seuils de proximité (pixels proches des teintes visées)
    mask = ((dist_to_blue < threshold) | (dist_to_pink < threshold)).astype(np.float32)

    # Flou gaussien pour adoucir
    mask_blur = cv2.GaussianBlur(mask, (31, 31), 0)

    # Remettre le masque dans l'image complète
    full_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
    full_mask[region_full[0]:region_full[1], region_full[2]:region_full[3]] = mask_blur

    return full_mask


#___________________________________________


def boost_nebula_colors(img, nebula_mask, strength=1.2):
    """
    Accentue les couleurs de la nébuleuse (bleu/rose) pour qu’elle ressorte mieux.
    """
    img = img.astype(np.float32)
    img_norm = img / 255.0

    # Accentuer les couleurs en les éloignant du gris (c.-à-d., augmenter la saturation)
    mean_color = np.mean(img_norm, axis=2, keepdims=True)
    color_boost = (img_norm - mean_color) * strength + mean_color

    # Appliquer le boost uniquement dans la nébuleuse
    mask_3d = np.expand_dims(nebula_mask, axis=2)
    boosted = img_norm * (1 - mask_3d) + color_boost * mask_3d

    return np.clip(boosted * 255, 0, 255).astype(np.uint8)



def boost_rose_in_nebula(img, mask_nebula, saturation_factor=2.5):
    """
    Booster la saturation uniquement sur les zones rosées de la nébuleuse.
    """
    # Convertir en HSV
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = cv2.split(img_hsv)

    # Détection de la teinte rose (150-175 dans l'échelle OpenCV [0-180])
    rose_mask = ((h >= 150) & (h <= 175)).astype(np.float32)

    # Masque combiné : rose dans la nébuleuse
    combined_mask = rose_mask * mask_nebula

    # Boost ciblé de la saturation
    s_boosted = s + combined_mask * saturation_factor * s
    s_boosted = np.clip(s_boosted, 0, 255)

    # Recompose et retourne
    img_hsv_boosted = cv2.merge([h, s_boosted, v])
    img_rgb = cv2.cvtColor(img_hsv_boosted.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return img_rgb



def remap_color_in_nebula(img, mask, source_color, target_color, threshold=60):
    """
    Remplace progressivement la couleur `source_color` par `target_color` dans la nébuleuse,
    en se basant sur la proximité de couleur et le masque.
    """
    img = img.astype(np.float32)
    source_color = np.array(source_color, dtype=np.float32)
    target_color = np.array(target_color, dtype=np.float32)
    
    # Calculer la distance euclidienne à la couleur source
    diff = np.linalg.norm(img - source_color, axis=2)
    weight = np.clip(1 - (diff / threshold), 0, 1)  # 1 si très proche, 0 si lointain
    weight *= mask  # Appliquer seulement dans la nébuleuse

    # Étendre weight à 3 canaux
    weight_3d = np.expand_dims(weight, axis=2)

    # Remplacer progressivement par la couleur cible
    new_img = img * (1 - weight_3d) + target_color * weight_3d
    return np.clip(new_img, 0, 255).astype(np.uint8)


#____________________________________

def enhance_contrast(img, mask, strength=1.2):
    """
    Renforce le contraste dans les zones brillantes en évitant le fond.
    mask doit être l'inverse du fond (1 = objets, 0 = fond)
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


# -----------------------------------------------
# Paramètres (y1, y2, x1, x2)
region_nebula = (1562, 1787, 2450, 2706) 
region_uniform = (70, 100, 60, 100)
blue_patch = (1655, 1715, 2523, 2567)
pink_patch = (1700, 1718, 2520, 2530)


# image empilée produite par m27_stack.py
img = cv2.cvtColor(cv2.imread(str(OUT / "aligned_stack_color.jpg")), cv2.COLOR_BGR2RGB)



#  AJOUT ICI : Correction de balance des couleurs brute
def balance_rgb_channels(img, r_factor=2.0, g_factor=1.0, b_factor=0.9):
    img = img.astype(np.float32)
    balanced = np.zeros_like(img)
    balanced[..., 0] = img[..., 0] * r_factor  # R
    balanced[..., 1] = img[..., 1] * g_factor  # G
    balanced[..., 2] = img[..., 2] * b_factor  # B
    return np.clip(balanced, 0, 255).astype(np.uint8)

img_balanced = balance_rgb_channels(img, r_factor=1.0, g_factor=1.0, b_factor=0.9)



# Correction du fond + construction des masques
img_corr, mask_fond = remove_background_soft(img_balanced, region_uniform, strength=1.5)
nebula_mask = build_nebula_mask(img, region_nebula, blue_patch, pink_patch, threshold=30)
mask_objets = 1 - mask_fond  # objets = 1, fond = 0

cv2.imwrite(str(OUT / "fond_attenue_v3.jpg"), cv2.cvtColor(img_corr, cv2.COLOR_RGB2BGR))

# Correction de la nébuleuse
source_rose = [100, 43, 53]  # Teinte terne d'origine détectée sur img_corr
rose_cible = [255, 170, 190]  # Rose clair, plus saturé


# soit en modifie artificiellement la teinte terne en rose
# img_boosted_nebula = remap_color_in_nebula(img_corr, nebula_mask, source_rose, rose_cible, threshold=70)

# soit on garde les couleurs de la nébuleuse et on fait une saturation
img_boosted_nebula = boost_nebula_colors(img_corr, nebula_mask, 1.7)


# Augmentation du constraste sur tous les objets
img_final = enhance_contrast(img_boosted_nebula, mask_objets, strength=2.0)



# --------------- Affichage ------------------

# Masuque de la nébuleuse
plt.figure(figsize=(10, 5))
plt.imshow(nebula_mask, cmap='hot')
plt.title("Masque de la nébuleuse M27")
plt.axis("off")
plt.tight_layout()
# plt.show()


# Image brute
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1)
plt.imshow(img)
plt.title("Originale")
plt.axis("off")

# Fond atténué
plt.subplot(1, 3, 2)
plt.imshow(img_corr)
plt.title("Fond atténué")
plt.axis("off")

# La nébuleuse saturée + contraste
plt.subplot(1, 3, 3)
plt.imshow(img_final)
plt.title("M27 mise en valeur")
plt.axis("off")

# plt.show()


# Sauvegarde des images
# cv2.imwrite(str(OUT / "remove_fond_soft.jpg"), cv2.cvtColor(img_corr, cv2.COLOR_RGB2BGR)) # intermediaire (sans contraste)
# cv2.imwrite(str(OUT / "avec_contraste.jpg"), cv2.cvtColor(img_final, cv2.COLOR_RGB2BGR))



# -------------------------------------------
# debug 

patch = img_corr[1700:1718, 2520:2530]
avg_color_rgb = np.mean(patch.reshape(-1, 3), axis=0).astype(np.uint8)
avg_hsv = cv2.cvtColor(np.uint8([[avg_color_rgb]]), cv2.COLOR_RGB2HSV)[0, 0]
print("Teinte moyenne (HSV) :", avg_hsv)
