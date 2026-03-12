# Cloud Removal: Problem, Dataset, and U-Net Model — Overview

This document explains the **problem statement**, the **AllClear dataset**, the **U-Net-based approach** from the Appel et al. paper (AIES-D-22-0055.1), and **how the model addresses the problem**, so you can implement a similar model for AllClear.

---

## The AllClear Dataset — In Simple Words

### What is each “thing” in the dataset?

Think of the dataset as **one task per row**: for a small patch of the Earth (an ROI) and a short time window, you get several images. Your job is to **produce a clean, cloud-free optical image** for that patch and time.

---

### **Sentinel-2 and “TOA” (s2_toa)**

- **Sentinel-2** is a **European satellite** that takes **normal photos of the Earth** — like a camera from space. It sees visible light (red, green, blue) and a few extra “colors” (wavelengths) that help with vegetation, water, etc. So each image has **multiple bands** (e.g. 10–13 channels), not just RGB.
- **TOA** = **Top Of Atmosphere**. It means the **brightness values in the image are as measured at the satellite** — i.e. what the sensor saw *before* correcting for the atmosphere (dust, gases, etc.). So **Sentinel-2 TOA** = “optical image of the ground as seen from space,” with multiple bands.
- **The catch:** If there are **clouds**, those pixels are **blocked** — you see cloud, not the land below. So **s2_toa** in the metadata = **optical images that can be cloudy**. You get **several dates** in a time window (e.g. 3 dates); some may be very cloudy, some less.

**In one line:** **s2_toa** = optical satellite images (possibly cloudy) of the same patch on several dates.

---

### **Sentinel-1 and “SAR” (s1)**

- **Sentinel-1** is another **European satellite**, but it doesn’t take normal photos. It sends **microwave pulses** down and measures what bounces back. That’s called **SAR** = **Synthetic Aperture Radar**.
- **Why it matters:** Microwaves **go through clouds**. So even when the sky is cloudy, SAR still “sees” the ground (buildings, soil, water, vegetation structure). So **SAR is your all-weather view** of the same patch.
- **s1** in the metadata = **SAR images** of the same patch and time window. They’re in a different “style” than optical (different geometry and look), but the dataset is prepared so they align to the same grid as Sentinel-2.

**In one line:** **s1** = radar images of the same patch that are **not blocked by clouds**, so the model can use them to guess what’s under the clouds in the optical image.

---

### **Target**

- **Target** = the **answer** your model is supposed to produce: **one cloud-free optical image** for that patch and a chosen date.
- In practice, the dataset builders picked a date in the time window where the image was **least cloudy** (or clear) and used that as the **reference** (ground truth). So **target** is a single `[date, file path]` pointing to that **reference image**.
- When you train or evaluate:
  - **Inputs:** cloudy optical (s2_toa) + SAR (s1), and optionally more dates.
  - **Output your model should produce:** an image that looks like the **target** (cloud-free optical).

**In one line:** **target** = the **cloud-free optical image** we want the model to recreate (the “correct answer” for that sample).

---

### **ROI**

- **ROI** = **Region Of Interest** — one small **patch of the Earth** (e.g. a few kilometers), identified by an ID and coordinates (latitude, longitude). All images in a sample refer to **the same ROI** (same patch, same grid), just from different sensors and/or dates.

---

### How one sample fits together

| What you get | Meaning in plain words | Role in the model |
|--------------|------------------------|-------------------|
| **roi** | Which patch of the Earth (ID + location). | Identifies the patch; not fed to the model. |
| **s2_toa** | Several **optical** images of that patch on different dates — **may contain clouds**. | **INPUT** — the cloudy optical data we want to “clean.” |
| **s1** | **Radar** images of that patch — **not blocked by clouds**. | **INPUT** — extra signal (all-weather) to help infer what’s under the clouds. |
| **target** | **One optical image** of that patch that is **cloud-free**. | **TARGET / GROUND TRUTH** — the cloud-free optical image the model should learn to produce. |

So for each sample: **inputs** = **s2_toa (cloudy optical) + s1 (SAR)**; **target** = **cloud-free optical**. You train the model so that its **output** (cloud-free optical) matches **target**. SAR is not the target — we already have it; we use it to help predict the missing clear optical view.

---

## 1. Problem Statement

### 1.1 In the paper (Appel et al., AIES 2024)

- **Task:** **Gap filling** in satellite image **time series**.
- **Cause of gaps:** Missing or invalid pixels, often due to **clouds**, sensor issues, or QA filtering.
- **Goal:** Given a spatiotemporal block of data with missing values (and a binary mask marking them), **predict the missing values** so the time series is complete.
- **Formulation:**  
  - **Input:** Block \( X \) (e.g. 128×128×16 in space×time) + binary mask \( M \) (1 = valid, 0 = missing).  
  - **Output:** Reconstructed block \( Y \) (same shape), with gaps “inpainted” using surrounding valid data and temporal context.

So the paper treats cloud-affected (or otherwise missing) pixels as **gaps to be filled** using a U-Net-like model with **partial convolutions**, rather than “cloud removal” in the sense of replacing cloudy optical pixels using SAR or other modalities.

### 1.2 In AllClear

- **Task:** **Cloud removal** in **multi-spectral optical** satellite imagery (Sentinel-2, Landsat 8/9).
- **Challenge:** Clouds block the surface in optical images; downstream applications need **cloud-free** reflectance.
- **Goal:** From **cloudy optical images** (and optionally **SAR**, **temporal** stacks, **cloud masks**), produce a **cloud-free optical image** for a chosen target date.
- **Formulation:**  
  - **Input:** Cloudy optical (e.g. Sentinel-2), optionally SAR (Sentinel-1), other dates (temporal), cloud masks.  
  - **Output:** Cloud-free optical image for the target date (reference = least-cloudy or clear acquisition).

So AllClear is **multi-modal cloud removal** with a clear reference image; the paper is **single-modality gap filling** with a mask. A “U-Net-based cloud removal model similar to the paper” for AllClear would: keep the **U-Net (and optionally partial convolutions)** idea, but adapt inputs/outputs to **optical + SAR + temporal → cloud-free optical** and use AllClear’s **metrics and train/test setup**.

---

## 2. The AllClear Dataset

### 2.1 Scale and role

- **~23,742 ROIs** globally, **~4 million images** in total.
- **Temporal coverage:** Full year **2022** per ROI.
- **Modalities:**
  - **Optical:** Sentinel-2, Landsat 8/9 (multi-spectral).
  - **SAR:** Sentinel-1 (all-weather).
  - **Auxiliary:** Cloud masks, land cover, etc. (mentioned in the benchmark; your test metadata uses a subset of fields).

### 2.2 Your file: `allclear_test_metadata.json`

- **Size:** One large JSON object (~3M+ characters).
- **Structure:** **One entry per test sample.**  
  - **Keys:** `roi<ID>_<start_date>_<end_date>` (e.g. `roi83528_2022-03-13_2022-03-28`).  
  - **Value:** One dict per sample.

**Fields in each sample (from your metadata):**

| Field     | Type   | Meaning |
|----------|--------|---------|
| `roi`    | list   | `[roi_id_string, [lat, lon]]` — ROI identifier and location. |
| `target` | list   | `[[timestamp, path]]` — **Reference (cloud-free) image**: single target date and path to the GeoTIFF (e.g. median composite). |
| `s2_toa` | list   | `[[timestamp, path], ...]` — **Sentinel-2 TOA** images in the time window (multiple dates). |
| `s1`     | list   | `[[timestamp, path], ...]` — **Sentinel-1** SAR images in the window. |

- Paths in the JSON point to the creators’ scratch paths; for your implementation you will map these to **your** local or downloaded paths (e.g. from `allclear_test_images.zip` or their download script).
- **Number of test samples** in this metadata: **3,698** (ROI × time-window combinations).

### 2.3 Metrics (from AllClear benchmark)

- **Primary:** **PSNR** (Peak Signal-to-Noise Ratio) — higher is better (reconstruction quality).
- **Scaling result:** PSNR improves from **28.47** to **33.87** with **30× more** training data.
- **Ablations:** Temporal length and per-modality (optical, SAR, etc.) importance.
- **Other common metrics** in cloud removal: **SSIM**, **MAE**, **RMSE** on clear pixels or full image.

### 2.4 Data attributes (for modeling)

- **Spatial:** Same ROI across modalities; images are **coregistered** (same grid) for fusion.
- **Temporal:** Each sample has a **time window** (start/end in the key) and multiple dates for `s2_toa` and `s1`; **target** is one reference date.
- **Channels:** Sentinel-2 multi-spectral (e.g. 10–13 bands depending on resolution); Sentinel-1 typically 1–2 polarizations (VV, VH). You may use a subset of bands for a first implementation.

---

## 3. The U-Net Model (from the paper)

### 3.1 Role of U-Net

- **Encoder–decoder** with **skip connections** (Ronneberger et al. style).
- Encoder: reduce spatial (and in the paper, temporal) resolution, increase channels.
- Decoder: upsample and merge with encoder features via skip connections, then refine.
- Good for **dense prediction** (per-pixel or per-voxel output) and for using **context** (surrounding valid pixels and time) to fill gaps.

### 3.2 Partial convolutions (paper’s main ingredient)

- **Ordinary convolution:** Uses all pixels in a kernel window.
- **Partial convolution:** Also takes a **binary mask** \( M \) (same shape as input). Only **valid** pixels (\( M=1 \)) contribute; missing (\( M=0 \)) are masked out.
- Formula (from paper): at each location, output  
  \( x' = \frac{ (K * (X \odot M)) \cdot |K| }{ \sum M } \) if \( \sum M > 0 \), else 0.  
  Then update the mask at that location to 1 if there was at least one valid pixel in the window.
- **Why useful for gaps/clouds:** The network never “sees” invalid pixels as real values; it only propagates information from **valid** pixels, so it naturally **inpaints** missing regions. No need to impute missing values before the net.

### 3.3 Paper’s architecture (3D spatiotemporal)

- **Input:** 3D block \( X \) of shape `(nx, ny, nt)` (e.g. 128×128×16) + mask \( M \) of same shape.
- **Layers:** **3D partial convolutions** (kernel and stride in space and time).
- **Encoder:** Strided partial conv blocks (e.g. stride 2 in space, 1 or 2 in time); resolution goes down, channels go up (e.g. 64 filters per block).
- **Decoder:** Upsample (e.g. `UpSampling3D`), **concatenate** with the corresponding encoder feature map (skip), then partial conv + ReLU until back to input size.
- **Output:** Same shape as input; typically one channel (e.g. CO) in the paper.
- **Training:** Create **artificial gaps** (e.g. ~30% of pixels via a simulated mask), train to reconstruct \( Y \) from \( X = Y \odot M \) and \( M \); loss = **MAE (or RMSE) on gap pixels only**. Optimizer: Adam, optional LR decay.

So in the paper: **U-Net + 3D partial convolutions + mask** = gap filling in a single variable (CO) over space and time.

---

## 4. How the model solves the problem

### 4.1 In the paper (gap filling)

1. **Input:** Incomplete block \( X \) + mask \( M \).
2. **Partial convolutions** only aggregate from valid pixels and update the mask through the network, so the representation is built from **valid observations only**.
3. **Encoder** captures **multi-scale context** (spatial and temporal).
4. **Skip connections** preserve fine spatial/temporal detail when upsampling.
5. **Decoder** produces a **dense prediction** that fills the gaps.
6. **Loss on gap pixels** trains the model to minimize error where data were missing, so the network learns to **inpaint** from context.

Result: Fast, data-driven gap filling (and optionally one-step-ahead forecasting) with performance comparable to statistical methods but much faster at inference.

### 4.2 For AllClear (cloud removal, adapted)

To use a “U-Net-based model similar to the paper” on AllClear you conceptually:

1. **Define inputs:**  
   - Cloudy optical (and optionally cloud mask as a channel or as a partial-conv mask).  
   - SAR (one or more dates).  
   - Optionally more optical dates (temporal stack).  
   So input can be **multi-channel and/or multi-temporal** (e.g. you form a 4D tensor and treat time as channels or as an extra dimension).

2. **Define output:**  
   - **Cloud-free optical** image for the target date (same grid and bands as your target).

3. **Architecture:**  
   - **Option A:** Standard U-Net (2D or 3D) that takes concatenated optical + SAR (and optional mask) and outputs cloud-free optical; no partial conv if you don’t mask cloud pixels explicitly.  
   - **Option B:** U-Net with **partial convolutions** where the **cloud mask** (1 = clear, 0 = cloudy) is used so the network only trusts clear pixels when building features and explicitly inpaints cloudy regions; this is “similar to the paper” in the gap-filling sense.

4. **Training:**  
   - **Inputs:** From metadata: `s2_toa` (cloudy), `s1`, and optionally cloud mask.  
   - **Target:** From `target` — path to the reference cloud-free image.  
   - **Loss:** e.g. L1 or L2 (or both) on pixels; optionally only on cloud pixels or only on clear pixels, depending on how you define the task.  
   - **Evaluation:** PSNR (and optionally SSIM, etc.) on the test set, matching AllClear’s benchmark.

So the **model “solves” the problem** by learning a mapping:  
**cloudy optical + SAR (+ temporal + mask) → cloud-free optical**, using a U-Net (and optionally partial convolutions) to fuse modalities and use context to replace cloudy pixels.

---

## 5. Summary table

| Aspect        | Paper (Appel et al.)              | AllClear dataset / benchmark      |
|---------------|-----------------------------------|-----------------------------------|
| **Problem**   | Gap filling in time series        | Cloud removal in optical imagery  |
| **Input**     | 3D block + mask                   | Cloudy S2 + S1 + temporal (+ mask)|
| **Output**    | Filled 3D block (e.g. CO)         | Cloud-free optical image          |
| **Data**      | Sentinel-5P CO (single variable)  | S2, Landsat, S1, 23k ROIs, 2022  |
| **Model**     | U-Net-like + 3D partial conv      | U-Net (and optionally partial conv)|
| **Training**  | Artificial gaps, MAE on gaps      | Supervised: input → target image  |
| **Metrics**   | MAE, RMSE, CC, R², POD, FAR, CSI  | PSNR (and scaling / ablations)    |
| **Your JSON** | —                                 | `roi`, `target`, `s2_toa`, `s1`   |

---

## 6. Next steps for implementation

1. **Data loader:** Parse `allclear_test_metadata.json`; for each sample load `s2_toa`, `s1`, and `target` from your local paths (map from JSON paths if needed). Handle multiple dates (e.g. stack or pick a fixed number of dates).
2. **Cloud mask:** If you have cloud masks (from auxiliary products or SCL), use them either as an input channel or as the mask for partial convolutions.
3. **Model:** Implement a 2D (or 3D) U-Net; optionally add partial convolution layers and pass a cloud mask. Input: concatenated optical + SAR (and optional mask); output: same spatial size and optical channels as target.
4. **Training:** Train with L1/L2 (and optionally perceptual/SSIM losses) on AllClear train/val splits; validate with PSNR (and SSIM if desired).
5. **Evaluation:** Run on test set using `allclear_test_metadata.json`, compute PSNR (and other metrics) to compare with the benchmark (e.g. 28.47 → 33.87 with more data).

If you tell me your preferred stack (e.g. PyTorch vs TensorFlow) and whether you want to start with “standard U-Net” or “U-Net + partial conv,” I can outline or write the concrete model and data-loading code next.
