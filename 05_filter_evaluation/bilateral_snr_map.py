import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


# Lecture de l'image
img = cv2.imread(str(DATA / "galaxy_fft_filtered.jpg"))

# Coordonnées de l'objet
y1, y2 = 710, 755
x1, x2 = 930, 980

# Coordonnées de la zone uniforme (fond)
yb1, yb2 = 400, 500
xb1, xb2 = 500, 600

# SNR de l'image non filtrée
snr_orig = img[y1:y2, x1:x2].mean() / img[yb1:yb2, xb1:xb2].std()

d = 9  # diamètre du voisinage spatial
sigma_space_range = np.linspace(1, 6, 20)
sigma_color_range = np.linspace(5, 200, 25)

# Matrice pour stocker les SNR
snr_map = np.zeros((len(sigma_space_range), len(sigma_color_range)))


for i, sigma_s in enumerate(sigma_space_range):
    for j, sigma_r in enumerate(sigma_color_range):
        # Applique le filtre bilatéral
        filtered = cv2.bilateralFilter(img, d, sigma_r, sigma_s).astype(np.float64)

        # Convertit en intensité (moyenne des canaux R, G, B)
        intensity = np.mean(filtered, axis=2)

        # Signal dans la zone de l'objet
        mean_signal = np.mean(intensity[y1:y2, x1:x2])

        # Bruit estimé dans la zone uniforme
        std_noise = np.std(intensity[yb1:yb2, xb1:xb2])

        # Calcul du SNR
        snr = mean_signal / (std_noise * snr_orig)
        snr_map[i, j] = snr



# Sauvegarde de la map
plt.figure(figsize=(10, 7))
plt.imshow(snr_map, cmap='plasma', origin='lower', aspect='auto',
           extent=[sigma_color_range[0], sigma_color_range[-1],
                   sigma_space_range[0], sigma_space_range[-1]])

plt.colorbar(label='SNR1 / SNR2')
plt.xlabel('SigmaColor')
plt.ylabel('SigmaSpace')
plt.title('Carte SNR(image filtrée) / SNR(image originale)')
plt.grid(False)
plt.tight_layout()
plt.savefig(str(OUT / "bilateral_snr_map.jpg"), dpi = 100)
