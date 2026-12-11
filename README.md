# Improving astronomical images by noise reduction and colour adjustment

**TIPE (CPGE, 2024–2025) · Tomass Mazurs** · theme *“Transition, transformation, conversion”*<br>
Original title: *Amélioration de la qualité des images astronomiques par réduction du bruit et ajustement des couleurs*

> **Problem statement.** To what extent can mathematical tools such as the Fast Fourier Transform (FFT) reduce noise in astronomical images, to make them easier to exploit?

The project studies two cases: a **Hubble Deep Field South** image, used to identify noise, compare filters and quantify their effect, and **amateur photographs of the Dumbbell Nebula (M27)**, processed from raw frames into a cleaner final image. Everything is written in Python with NumPy and OpenCV.

**Presentation slides:** [`docs/TIPE_slides.pdf`](docs/TIPE_slides.pdf) · **Code listing given to the examiners:** [`docs/TIPE_code_listing.pdf`](docs/TIPE_code_listing.pdf)

---

## Key results

### 1. Two families of noise

![Test pattern with Gaussian and Poisson noise](docs/figures/noise_models.jpg)

**Gaussian noise** is added to the signal independently of it, so it is equally visible in dark and bright areas. **Poisson (photon) noise** depends on the signal: its standard deviation is √λ for an expected intensity λ, so it grows with brightness but becomes *relatively* smaller (σ/λ = 50 % at λ = 4, only 6.7 % at λ = 225). Above, the black area stays clean under Poisson noise, while the white one does not.
*Code: [`02_noise_models/`](02_noise_models)*

### 2. Reading an image in the frequency domain

![Synthetic images and their FFT magnitude spectra](docs/figures/spectra_gallery.jpg)

Building intuition on synthetic images: periodic patterns concentrate their energy in a few points of the spectrum, and sharp edges spread it along a line perpendicular to the edge.
*Code: [`01_fourier_basics/`](01_fourier_basics)*

### 3. A low-pass mask cannot separate noise from galaxies…

![Circular low-pass mask with increasing radius R](docs/figures/lowpass_mask.jpg)

Keeping only the frequencies inside a circle of radius R removes the noise only when R is so small that the galaxies are blurred too (R = 100), with ringing artefacts at even smaller radii. As R grows, the noise comes back together with the details: **noise and small galaxies share the same high frequencies.**
*Code: [`03_frequency_filtering/circular_mask_sweep.py`](03_frequency_filtering/circular_mask_sweep.py)*

### 4. …but frequency filtering is very effective on periodic noise

![Periodic stripe noise removed by cancelling two peaks of the spectrum](docs/figures/periodic_noise.jpg)

Periodic stripes appear as just **two symmetric peaks** in the spectrum. Setting these two coefficients to zero and applying the inverse FFT removes the stripes while leaving the rest of the image essentially unchanged.
*Code: [`02_noise_models/add_stripe_noise.py`](02_noise_models/add_stripe_noise.py) → [`03_frequency_filtering/frequency_mask_filter.py`](03_frequency_filtering/frequency_mask_filter.py)*

### 5. Spatial filtering: the bilateral filter preserves edges

![Unfiltered, Gaussian-filtered and bilateral-filtered galaxy](docs/figures/gaussian_vs_bilateral.jpg)

A Gaussian filter weights neighbours by distance only, so it also blurs the galaxy's edges. The **bilateral filter** also weights neighbours by how close their intensity is, so it smooths uniform regions while preserving edges. On the regions measured in the project, the background standard deviation drops from **9.9 to 3.3** (Gaussian) and **2.3** (bilateral), while the galaxy's mean brightness stays at 160.
*Code: [`04_spatial_filtering/spatial_filters.py`](04_spatial_filtering/spatial_filters.py)*

### 6. Quantifying the improvement with the SNR

<img src="05_filter_evaluation/results/bilateral_snr_map.jpg" width="560" alt="Map of SNR(filtered) / SNR(original) as a function of the bilateral filter parameters">

With **SNR = μ_object / σ_background**, the map shows the gain SNR(filtered) / SNR(original) for each pair of bilateral parameters. It reaches **≈ 6.8 at σColor = 200, σSpace = 6**, and ≈ 5 for σColor = 75, σSpace = 10. The highest values also come with stronger smoothing, so the map was used together with a visual comparison (slide 28).
*Code: [`05_filter_evaluation/bilateral_snr_map.py`](05_filter_evaluation/bilateral_snr_map.py)*

### 7. Real amateur data: the Dumbbell Nebula (M27)

![M27 processing pipeline: single frame, stack, background attenuation, final](docs/figures/m27_pipeline.jpg)

1. **Stacking:** five 3-minute exposures are aligned by **phase correlation** (the translation between frames is estimated from the FFT) and averaged, which evens out the background noise.
2. **Background attenuation:** the mean colour of a uniform patch of sky is subtracted, weighted by a smooth mask that is strongest in the darkest regions.
3. **Nebula enhancement:** a mask built from the colour distance to the nebula's blue and pink tones restricts a saturation boost to the nebula, and a contrast boost is applied to the bright objects.

*Code: [`06_astrophotography/m27_stack.py`](06_astrophotography/m27_stack.py) → [`m27_enhance_v2.py`](06_astrophotography/m27_enhance_v2.py)*

---

## Repository structure

| Folder | What it covers |
|---|---|
| [`01_fourier_basics/`](01_fourier_basics) | 2D FFT of synthetic images (lines, squares, circles, gratings, cosine patterns) |
| [`02_noise_models/`](02_noise_models) | Periodic stripe noise, ripple (moiré) noise, Gaussian and Poisson noise |
| [`03_frequency_filtering/`](03_frequency_filtering) | FFT → spectrum filtering → inverse FFT: circular low/high/band-pass masks, stripe removal, convolution of the spectrum |
| [`04_spatial_filtering/`](04_spatial_filtering) | Gaussian, median and bilateral filters |
| [`05_filter_evaluation/`](05_filter_evaluation) | Standard deviation, relative contrast and SNR measurements on selected regions |
| [`06_astrophotography/`](06_astrophotography) | M27 stacking and enhancement (`v1`/`v3` are earlier/experimental versions); white balance tests on M33 |
| [`data/`](data) | Input images shared by all scripts |
| [`docs/`](docs) | Presentation slides, code listing, README figures |

Each section has a `results/` folder with the images and plots produced by its scripts.

## Running

```bash
pip install -r requirements.txt
python 03_frequency_filtering/frequency_mask_filter.py
```

Scripts read their inputs from `data/` and write to the `results/` folder next to them, so they can be run from any directory. Some open matplotlib/OpenCV windows. Code comments are in French.

<details>
<summary>Where to find the scripts of the printed code listing</summary>

The listing in `docs/` is the version shown at the exam; a few parameters differ slightly from the files here.

| Name in the listing | File in this repository |
|---|---|
| `ajouter_bruit_gauss_poisson.py` | [`02_noise_models/add_gaussian_poisson_noise.py`](02_noise_models/add_gaussian_poisson_noise.py) |
| `filtrage_convolution.py` | [`04_spatial_filtering/spatial_filters.py`](04_spatial_filtering/spatial_filters.py) |
| `tracer_map_SNR.py` | [`05_filter_evaluation/bilateral_snr_map.py`](05_filter_evaluation/bilateral_snr_map.py) |
| `fft_grayscale.py` | [`03_frequency_filtering/fft_grayscale.py`](03_frequency_filtering/fft_grayscale.py) |
| `filtrage_masque_couleur.py` | [`03_frequency_filtering/frequency_mask_filter.py`](03_frequency_filtering/frequency_mask_filter.py) |
| `couper_image.py` | [`05_filter_evaluation/crop_region.py`](05_filter_evaluation/crop_region.py) |
| `merge.py` | [`06_astrophotography/m27_stack.py`](06_astrophotography/m27_stack.py) |
| `Calibrate.py` | [`06_astrophotography/m27_enhance_v2.py`](06_astrophotography/m27_enhance_v2.py) |

</details>

## Data and credits

- `galaxy.jpg`, `galaxy1.jpg`: Hubble Deep Field South (NASA/ESA, Hubble Space Telescope). `galaxy1_stripes.jpg` and `galaxy_fft_filtered.jpg` are derived from it.
- `m27/frame1–5.jpg`, `m33_triangulum.png`: amateur astrophotographs (Canon 600D on an 80 mm refractor) from a public GitHub repository of raw astrophotography data. The raw CR2 files are not included.
- `m27_enhance_v1.py` and `m33_white_balance.py` expect input images that are not part of this repository (see the comments in those files).

## About this repository

The research, experiments, code and results are my own work. I carried out this project during my CPGE years and presented it myself at the TIPE oral exam of the *concours* in 2025; the slides and code listing from that presentation are in [`docs/`](docs).

Before publishing it, I used **Claude** (an AI assistant by Anthropic) to organise the repository for readers: restructuring and renaming folders and files, removing duplicates, making the scripts runnable from any directory, and writing this README, with figures assembled from the project's existing results. The algorithms, parameters and results themselves were not changed.
