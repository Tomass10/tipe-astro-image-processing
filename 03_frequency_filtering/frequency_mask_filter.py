import numpy as np
import cv2

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

# Chargement de l'image
image = cv2.imread(str(DATA / "galaxy1_stripes.jpg"))
if image is None:
    raise Exception("Image is not loaded")

# Les dimensions de l'image
h, w, _ = image.shape


def create_circular_mask(h, w, radius):
    ''' Crée un masque circulaire passe-bas (ou passe-haut si l'on change le sens de l'inégalité ci-dessous) '''
    center_x, center_y = w // 2, h // 2  # centre du domaine fréquentiel
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2) # matrcice des distances au centre
    
    mask = (dist_from_center <= radius) #+ (dist_from_center >= 600)# on garde les basses fréquences
    mask[center_y][center_x] = 1 # inclut-on la fondamentale dans le masque?
    return mask

# Rayon pour le filtre
radius = 1000 # ajuster comme on veut
mask = create_circular_mask(h, w, radius) # Création du masque


# matrices de convolution (pour des tests)
sharpen = np.array([[0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]])

gauss_kernel = 1/16 * np.array([[1, 2, 1],
                                [2, 4, 2],
                                [1, 2, 1]])


# On filtre chaque canal BGR séparemment 
filtered_channels = []
for i in range(3):  # itération sur B, G, R
    # FFT
    dft = np.fft.fft2(image[:, :, i])
    dft_shifted = np.fft.fftshift(dft)

    # Amplitude et phase
    mag = np.abs(dft_shifted)
    phase = np.angle(dft_shifted)

    # ici on pourrait sauvegarder les images des spectres de l'ampitude (en echelle log) et de la phase
    # pour chaque canal BGR (comme dans fft_grayscale.py)


    # On applique le masque à l'amplitude
    # t = mag[h//2, w//2]
    # # mag[h//2, w//2] = 0
    # # mag[h//2, :] = 0
    mag[h//2, w//2-20] = 0
    mag[h//2, w//2+20] = 0
    # mag[h//2, w//2] = t
    # cv2.imwrite(str(OUT / f"magtest{i}.jpg"), cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX))

    # mag_filtered = mag * mask


    # Conversion en spectre complexe
    complex_spectrum = mag * np.exp(1j * phase)

    # IFFT
    dft_shifted_back = np.fft.ifftshift(complex_spectrum)
    image_reconstructed = np.fft.ifft2(dft_shifted_back)

    # Amplitude
    image_reconstructed = np.abs(image_reconstructed)
    # image_reconstructed = cv2.normalize(image_reconstructed, None, 0, 255, cv2.NORM_MINMAX)
   
    # On ajoute le canal filtré dans la liste
    filtered_channels.append(image_reconstructed.astype(np.uint8))

# On fusionne les canaux traités dans l'image en couleur
image_reconstructed = cv2.merge(filtered_channels)

# application des matrices de convolution sur l'image filtrée (non obligatoire, juste des tests)
# image_reconstructed = cv2.filter2D(src=image_reconstructed, ddepth=-1, kernel=gauss_kernel)
# image_reconstructed = cv2.bilateralFilter(image_reconstructed, d=5, sigmaColor=30, sigmaSpace=100)

# Sauvegarde de l'image
cv2.imwrite(str(OUT / "img_reconstructed_color.jpg"), image_reconstructed)
