import numpy as np
import cv2

from pathlib import Path

# Chemins relatifs à ce fichier : le script peut être lancé depuis n'importe quel dossier
ROOT = Path(__file__).resolve().parents[1]  # racine du dépôt
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results" / "circular_masks_phase"
OUT.mkdir(parents=True, exist_ok=True)

# Load the image in color

# image M27 produite par 06_astrophotography/m27_enhance_v1.py
image = cv2.imread(str(ROOT / "06_astrophotography" / "results" / "m27" / "avec_sharp.jpg"))
if image is None:
    raise Exception("Image is not loaded")
             

# Get image dimensions
h, w, _ = image.shape
print(h, w)

# Function to create a circular low-pass filter mask
def create_circular_mask(h, w, r, f):
    center_x, center_y = w // 2, h // 2  # Center of frequency domain
    Y, X = np.ogrid[:h, :w]
    # print(Y)
    # print(X+Y)
    dist_from_center = np.sqrt((X - center_x) ** 2 + (Y - center_y) ** 2)
    
    mask = (dist_from_center <= r) # Keep low frequencies
    mask[center_y][center_x] = f # inclut-on la fréquence moyenne dans le masque
    return mask

def test(r, f):

    # Create the low-pass filter mask
    mask = create_circular_mask(h, w, r, f)


    # Process each channel separately
    filtered_channels = []
    for i in range(3):  # Loop over B, G, R channels
        # Apply FFT and shift zero frequency to center
        dft = np.fft.fft2(image[:, :, i])
        dft_shifted = np.fft.fftshift(dft)

        # Get magnitude and phase
        mag = np.abs(dft_shifted)
        phase = np.angle(dft_shifted)

        # Apply mask to magnitude spectrum
        phase_filtered = phase * mask
        # mag_filtered = cv2.filter2D(src=mag_filtered, ddepth=-1, kernel=gauss_kernel)

        # Convert back to complex spectrum
        complex_spectrum = mag * np.exp(1j * phase_filtered)

        # Shift back and apply inverse FFT
        dft_shifted_back = np.fft.ifftshift(complex_spectrum)
        image_reconstructed = np.fft.ifft2(dft_shifted_back)

        # Take magnitude and normalize
        image_reconstructed = np.abs(image_reconstructed)
        # image_reconstructed = cv2.normalize(image_reconstructed, None, 0, 255, cv2.NORM_MINMAX)

        # Store the filtered channel
        filtered_channels.append(image_reconstructed.astype(np.uint8))

    # Merge the processed channels back into a color image
    image_reconstructed = cv2.merge(filtered_channels)

    # image_reconstructed = cv2.filter2D(src=image_reconstructed, ddepth=-1, kernel=gauss_kernel)

    # Save the reconstructed image
    if f == 0:
        k = 'n'
    else:
        k = 'y'
    cv2.imwrite(str(OUT / f"r{r}{k}.jpg"), image_reconstructed)

l = np.arange(0, 3000, 100) # liste des rayons
for i in l:
    test(i, 1)
