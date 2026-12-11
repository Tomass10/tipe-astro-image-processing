import numpy as np
import cv2

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def gaussian(image, mean, sigma):
    gaussian_noise = np.random.normal(mean, sigma, image.shape)
    
    # To generate galaxy with gauss noise
    # m = np.mean(cv2.imread(str(DATA / "background_sample.png")))
    # gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    # norm = cv2.normalize(gray, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    # mask = 1.0 - norm
    # mask = cv2.GaussianBlur(mask, (1, 1), 0)
    # mask = np.expand_dims(mask, axis=2)

    # noisy = gaussian_noise*mask + image
    # noisy = np.clip(noisy, 0, 255)
    # return noisy


    #
    noisy_image = image + gaussian_noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8) 
    
    return noisy_image


def add_poisson_noise(image):
    # Scale the image to a higher intensity level to simulate photon counts
    image = image.astype(np.float32)
    max_val = image.max()

    # Normalize to [0, 1], then rescale to a fake "photon count" level
    image_scaled = image / max_val * 255.0

    # Simulate Poisson noise
    noisy = np.random.poisson(image_scaled).astype(np.float32)

    # Rescale back to original dynamic range
    noisy = noisy / 255.0 * max_val
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)

    return noisy




# Reading the image
img = cv2.imread(str(DATA / 'test_pattern.jpg'))
# print(type(img[0][0][0]))

# Adding noise
gaussian_img = gaussian(img, 0, 20) # 95% of values are in [μ - 2σ, μ + 2σ] 
poisson_img = add_poisson_noise(img)

# Display
# cv2.imshow('gaussian', gaussian_img)
# cv2.imshow('poisson', poisson_img)
# cv2.waitKey()
# cv2.destroyAllWindows()

cv2.imwrite(str(OUT / "gaussian.jpg"), gaussian_img)
cv2.imwrite(str(OUT / "poisson.jpg"), poisson_img)
