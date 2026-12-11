# programme pour extraire une partie (un rectangle) d'une image
# utilisée pour extraire les zones uniformes et les objets lumineux dans galaxy1.jpg ou m27
# on peut ainsi comparer le SNR, le STD et le contraste avant/après le filtrage

import numpy as np
import cv2

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "crops"
OUT.mkdir(parents=True, exist_ok=True)


img = cv2.imread(str(DATA / 'galaxy_fft_filtered.jpg'))

if img is None:
    raise Exception('Image not loaded')

h, w, _ = img.shape


'''m27'''
# band = img[1562:1787, 2450:2706] # nebuleuse
# band = img[1655:1715, 2523:2567]
# band = img[1700:1718, 2520:2530]
# band = img[70:100, 60:100]
# band = img[45:100, 230:280]


'''galaxy1.jpg'''
# band = img[598:622, 1146:1167] # zone avec un très petit objet
# band = img[598:655, 362:422] # zone avec un petit objet 
# band = img[600:640, 715:755] # objet moyen 
# band = img[720:765, 50:95] # objet moyen
# band = img[675:795, 890:1015] # grand objet
# band = img[710:755, 930:980] # grand objet coupe
band = img[400:500, 500:600] # uniforme
# band = img[0:h//2, w-h//2-80:]
# band = img[50:140, 120:190] # zone uniforme
# band = img[325:450, 270:410] # petits objets 125x140

'''stripes fft'''
# band = img[479:529, 575:626]

'''difference.jpg'''
# band = img[1200:2100, 1900:3200]

'''test_pattern.jpg : + poisson + gauss'''
# band = img[525:575, 475:525] # partie grise
# band = img[0:50, 0:50] # partie noire
# band = img[525:575, 475:525] # partie blanche

cv2.imwrite(str(OUT / 'band.jpg'), cv2.resize(band, (420, 375), interpolation=cv2.INTER_NEAREST))
# cv2.imwrite(str(OUT / 'band.jpg'), band)
