"""Les mesures sont faites sur galaxy1.jpg"""

import numpy as np
import cv2
import matplotlib.pyplot as plt

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)

# Lecture de l'image
image = cv2.imread(str(DATA / "galaxy_fft_filtered.jpg"))
if image is None:
    raise Exception("Image is not loaded")
             
h, w, _ = image.shape


def snr(filt_img, noisy_img):
    filt_img = filt_img.astype(np.float64)
    noisy_img = noisy_img.astype(np.float64)
    noise = noisy_img - filt_img


    snr_db = 20*np.log10(np.mean(filt_img)/np.mean(noise))

    return snr_db


def contrast(img): # contraste relatif
    return (np.max(img) - np.median(img)) / np.median(img)

def test(img, sigma):
    img = img.astype(np.float64)
    filtered = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)

    objets = [filtered[400:500, 500:600], filtered[598:622, 1146:1167], filtered[598:655, 362:422], filtered[600:640, 715:755],  filtered[720:765, 50:95], filtered[675:795, 890:1015]]
    # uniforme, très petit, petit, moyen, moyen, grand

    # on retourne soit le contraste relatif, soit l'écart-type, soit SNR
    filtered = [np.std(objet) for objet in objets]
    # filtered = [contrast(objet) for objet in objets]
    
    return filtered


sigma_l = np.arange(0.2, 10.1, 0.2)
std_uni_values = []
std_obj1_values = []
std_obj2_values = []
std_obj3_values = []
std_obj4_values = []
std_obj5_values = []
snr_values = []



for s in sigma_l:
    std_cur_uni, std_cur_obj1, std_cur_obj2, std_cur_obj3, std_cur_obj4, std_cur_obj5 = test(image, s)
    std_uni_values.append(std_cur_uni)
    std_obj1_values.append(std_cur_obj1)
    std_obj2_values.append(std_cur_obj2)
    std_obj3_values.append(std_cur_obj3)
    std_obj4_values.append(std_cur_obj4)
    std_obj5_values.append(std_cur_obj5)

    filtered = cv2.GaussianBlur(image, (0, 0), sigmaX=s)
    snr_values.append(snr(filtered, image))


# A changer STD en contraste relatif si c'est lui qui est calculé
plt.plot(sigma_l, std_obj1_values, label="très petit obj", color = 'c')
plt.plot(sigma_l, std_obj2_values, label="petit obj", color = 'g')
plt.plot(sigma_l, std_obj3_values, label="obj moyen", color = 'b')
plt.plot(sigma_l, std_obj4_values, label="obj moyen", color = 'darkblue')
plt.plot(sigma_l, std_obj5_values, label="obj grand", color = 'k')
plt.plot(sigma_l, std_uni_values, label="zone uniforme", color = 'r')
# plt.plot(sigma_l, snr_values, label="SNR", color = 'r')
plt.xlabel("SigmaX")
plt.ylabel("Contraste : (max - median) / mdeian)")
plt.title("Évolution du contraste relatif en fonction de sigmaX")
plt.legend()
plt.grid(True)
plt.savefig(str(OUT / 'snr_graph_param.png'))
