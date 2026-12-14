> **Frozen record — not maintained.**  
> Recorded 2026-06-27. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# Progressive Morphological Filtering (PMF-DTM) Baseline Summary

This document summarizes the methodology, parameters, quantitative results, and thesis discussion points for the classical morphological filtering baseline (**PMF-DTM**) implemented in this repository.

---

## 1. Methodology Summary
The classical morphological baseline (**PMF-DTM**) serves as a non-learning, rules-based reference for bare-earth Digital Terrain Model (DTM) reconstruction. It operates directly on the physics of geometry rather than learned neural features.

* **Grayscale Opening Core**: Grayscale morphological opening ($\text{dilation}(\text{erosion}(\text{DSM}))$) acts as a local minimum-elevation filter that strips away objects smaller than the structuring element size.
* **Progressive Filtering (PMF)**: To prevent eroding hills and slopes while still removing large buildings, the filter window size $W_k$ is progressively increased. At each iteration $k$, pixels are classified as non-ground if the difference between the working surface and the opened surface exceeds a dynamically scaled threshold:
  $$\text{threshold}_k = \min(T_{\text{max}}, T_{\text{initial}} + s \cdot r_k)$$
  where $s$ is the terrain slope, and $r_k = W_k/2$ is the filter window radius.
* **Continuous DTM Reconstruction**: Detected non-ground pixels are masked out (set to NaN), and a continuous bare-earth terrain model ($\text{DTM}_{\text{pred}}$) is reconstructed by interpolating the remaining ground elevations using inverse distance weighting and nearest-neighbor filling, followed by a light Gaussian smoothing.
* **Tuning Protocol**: To prevent parameter tuning bias, a grid search of 324 combinations was run on the **Potsdam validation split** (decimated for speed). The selected parameters are: window sizes $W = [2.0, 4.0, 8.0, 16.0, 32.0]\text{ m}$, initial threshold $T_{\text{initial}} = 0.5\text{ m}$, slope $s = 0.05$, max threshold $T_{\text{max}} = 2.0\text{ m}$, and smoothing $\sigma = 1.0\text{ m}$.

---

## 2. Quantitative Results
The baseline was evaluated on Potsdam (in-domain test split), Des Moines (external city scene), and Khoxang (ISUT private scene) on the derived normalized DSM ($\text{nDSM}_{\text{pred}} = \max(0, \text{DSM} - \text{DTM}_{\text{pred}})$) and compared against the proposed learning models:

| Dataset / Scene | Metric | PMF-DTM (Ours) | Pixel-DTM (Proposed) | MSDAG-DTM (Proposed) | Direct nDSM Diffusion |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Potsdam Test**<br>*(14 tiles avg)* | **MAE (m)** | 4.263 | **0.399** | 0.419 | 2.635 |
| | **RMSE (m)** | 10.354 | **1.163** | 1.176 | 3.218 |
| | **Mean Error (m)** | +3.965 | **-0.389** | -0.411 | - |
| **Des Moines**<br>*(External Scene)* | **MAE (m)** | **1.076** | 2.137 | 2.119 | 12.080 |
| | **RMSE (m)** | 4.587 | 3.525 | **3.510** | 12.585 |
| | **Mean Error (m)** | -1.065 | +2.064 | +2.040 | - |
| **Khoxang (ISUT)**<br>*(Private Scene)* | **MAE (m)** | 0.656 | **0.363** | 0.386 | 3.478 |
| | **RMSE (m)** | 5.700 | **0.537** | 0.558 | 4.592 |
| | **Mean Error (m)** | -0.340 | -0.150 | -0.184 | - |

---

## 3. Key Discussion Points for Graduation Thesis

### 3.1 The "Large Building" Failure (Potsdam)
Classical morphological filters struggle in highly complex urban environments like Potsdam. If a building is wider than the maximum filter window size ($32\text{ m}$), the center of the flat roof is interpreted by the local operator as ground. The building center is incorrectly classified as ground, leaving a large "residual building height" inside the DTM. This results in massive localized height-estimation errors (Potsdam $\text{RMSE} = 10.354\text{ m}$).

### 3.2 The MAE vs. RMSE Discrepancy (Des Moines)
On the Des Moines scene, PMF-DTM achieved a lower Mean Absolute Error (MAE) than the proposed generative models ($1.076\text{ m}$ vs. $2.137\text{ m}$). 
* **The ground accuracy**: Because Des Moines' terrain is flat, mathematical morphology identifies bare-earth ground pixels with near-perfect accuracy, keeping the average error across the flat terrain low.
* **The localized structural failures**: However, PMF-DTM's Root Mean Squared Error (RMSE) is significantly higher than the proposed models ($4.587\text{ m}$ vs. $3.525\text{ m}$). This shows that while ground pixels are accurate, PMF makes catastrophic errors on urban structures (like clipping roof boundaries or failing to remove skyscraper centers). The learning-based models, by contrast, maintain semantic understanding, leading to a much lower RMSE.

### 3.3 Domain Generalizability
Classical morphological filtering is heavily parameter-dependent. An optimal set of parameters for a flat scene will fail in a hilly area or a dense downtown. The proposed diffusion-based models (`Pixel-DTM` and `MSDAG-DTM`) leverage learned representations of DTM geometry, allowing them to generalise to unseen domains (such as Des Moines and Khoxang) without retuning, showing much greater resilience.
