# Pre-Registered Evaluation Protocol: 2021 Out-of-Year Generalization Testing

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Domain:** North Indian Ocean ($5.00^\circ\text{N}–30.00^\circ\text{N}$, $45.00^\circ\text{E}–105.00^\circ\text{E}$, $0.25^\circ$ grid, 15 standard depths: $0\text{--}1000\text{ m}$)  
**Target Horizon:** Calendar Year 2021  
**Working Branch:** `experiment/generalization-2021-blind`  
**Evaluation Status:** PRE-REGISTERED PRIOR TO 2021 DATA INGESTION AND MODEL INFERENCE  
**Governance Directive:** ZERO DATA LEAKAGE — FROZEN WEIGHTS — ZERO RETRAINING — ZERO FINE-TUNING  

---

## 1. Executive Charter & Scientific Rationale

Following the completion and forensic methodological audit of the 2019 out-of-year evaluation (`reports/exploratory/GENERALIZATION_2019_METHODS_CORRECTION.md`), calendar year 2019 is classified as a **consumed test dataset**. Under scientific governance principles, no further hyperparameter tuning, model re-weighting, or architectural iteration may be performed against 2019 data.

To provide a genuinely independent, leak-free verification of generalization capability under distinct oceanographic and interannual climate conditions (e.g., transition from positive IOD / weak El Niño conditions to persistent La Niña / negative IOD conditions in 2021), this document establishes the pre-registered protocol for evaluating frozen candidate models on **Calendar Year 2021**.

All model weights, scaling parameters, climatological priors, and blending schedules are strictly frozen as of 2020 training and verified against SHA-256 cryptographic hashes prior to pipeline execution.

---

## 2. Predeclared Evaluation Windows

To ensure strict comparability with the 2019 generalization evaluation while also providing a comprehensive annual climate-state stress test, two evaluation periods are formalised:

### Evaluation A: Primary Calendar-Matched Benchmark
* **Period:** 1 January 2021 through 9 September 2021 (inclusive).
* **Calendar Span:** Exactly 252 calendar days.
* **Days Evaluated:** All 252 days ($t = 0$ to $t = 251$).
* **Temporal Edge Handling:** Zero warm-up exclusions. Days $0$ through $3$ utilize causal edge padding along the time axis (replicated previous day slices) to satisfy the 5-day spatiotemporal receptive field, identical to the 2019 protocol.
* **Purpose:** Direct, apple-to-apple comparison with the 2019 Evaluation A benchmark (1 Jan 2019 – 9 Sep 2019, 252 days) and 2020 Days 0–252.

### Evaluation B: Full-Year Climate Stress Test
* **Period:** 1 January 2021 through 31 December 2021 (inclusive).
* **Calendar Span:** Exactly 365 calendar days.
* **Days Evaluated:** All 365 days ($t = 0$ to $t = 364$).
* **Temporal Edge Handling:** Causal edge padding on days $0\text{--}3$; complete temporal continuity through December 31.
* **Purpose:** Unbiased annual cycle evaluation spanning the Northeast Monsoon, Pre-Monsoon transition, Southwest Monsoon, and Post-Monsoon transition.

---

## 3. Spatial Domain, Gridding, and Target Variables

### Spatial Bounding Box
* **Latitude Range:** $5.00^\circ\text{N}$ to $30.00^\circ\text{N}$ (101 latitude bins at $0.25^\circ$ resolution).
* **Longitude Range:** $45.00^\circ\text{E}$ to $105.00^\circ\text{E}$ (241 longitude bins at $0.25^\circ$ resolution).
* **Horizontal Grid:** $101 \times 241 = 24,341$ points per horizontal layer.
* **Geographic Ocean Mask:** Certified static land/sea mask (`geographic_ocean_mask`), yielding exactly $11,351$ valid oceanic columns per time step ($2,860,452$ oceanic column evaluations in Evaluation A).

### Sub-Basin Definitions
* **Arabian Sea (AS):** $5.00^\circ\text{N}$ to $25.00^\circ\text{N}$, $45.00^\circ\text{E}$ to $77.00^\circ\text{E}$.
* **Bay of Bengal (BoB):** $5.00^\circ\text{N}$ to $23.00^\circ\text{N}$, $80.00^\circ\text{E}$ to $100.00^\circ\text{E}$.
* **Equatorial Indian Ocean (EIO):** $5.00^\circ\text{N}$ to $10.00^\circ\text{N}$, $60.00^\circ\text{E}$ to $95.00^\circ\text{E}$.

### Vertical Grid: 15 Canonical Standard Depths
The vertical target vector $\vec{\theta}$ comprises potential temperature ($\theta_o$, in $^\circ\text{C}$) sampled at 15 discrete standard depths:
$$\mathbf{D} = [0.494, 9.573, 21.60, 31.80, 45.39, 67.92, 105.0, 150.0, 222.0, 310.0, 420.0, 560.0, 700.0, 850.0, 1000.0]\text{ meters}$$

Bathymetric validity is strictly enforced via the 3D static bathymetric mask (`depth_valid_mask`), ensuring bathymetric ocean floor points are excluded from vertical metric computations.

---

## 4. Input Observational Streams & Data Harmonization

All six authentic satellite remote-sensing streams and one in-situ reference dataset are acquired directly from official upstream endpoints:

| Dataset Stream | Source / Endpoint | Variable(s) | Native Resolution | Target Grid |
| :--- | :--- | :--- | :--- | :--- |
| **OSTIA SST** | UK Met Office / Copernicus Marine (`METOFFICE-GLO-SST-L4-REP-OBS-SST`) | `analysed_sst` ($^\circ\text{C}$) | $0.05^\circ$ daily | $0.25^\circ$ daily |
| **SSS** | Copernicus Multi-Obs (`cmems_obs-mob_glo_phy-sss_my_multi_P1D`) | `sos` ($\text{psu}$) | $0.25^\circ$ daily | $0.25^\circ$ daily |
| **DUACS SLA** | Copernicus Marine (`c3s_obs-sl_glo_phy-ssh_my_twosat-l4-duacs-0.25deg_P1D`) | `sla`, `adt` ($\text{m}$) | $0.25^\circ$ daily | $0.25^\circ$ daily |
| **OSCAR Currents** | NASA PO.DAAC (`OSCAR_L4_OC_FINAL_V2.0`) | `u`, `v` ($\text{m/s}$) | $0.25^\circ$ daily | $0.25^\circ$ daily |
| **CCMP Winds** | NASA PO.DAAC / RemSS (`CCMP_WINDS_10M6HR_L4_V3.1`) | `uwnd`, `vwnd` ($\text{m/s}$) | $0.25^\circ$ 6-hourly (averaged to daily) | $0.25^\circ$ daily |
| **GLORYS Targets** | Copernicus Marine (`cmems_mod_glo_phy_my_0.083deg_P1D-m`) | `thetao` ($^\circ\text{C}$, 15 depths) | $0.083^\circ$ daily | $0.25^\circ$ daily |
| **ARGO Float Profiles**| IFREMER / Coriolis ERDDAP (`ArgoFloats`) | `temp` ($^\circ\text{C}$ vs pressure) | Vertical profile | Discrete depth matchup |

---

## 5. Strict Zero-Data-Leakage Governance & Frozen Artifacts

To prevent any form of look-ahead bias or target contamination:
1. **Scaler Statistics:** Normalized exclusively using the frozen 2020 training statistics (`data/metadata/tabular_scaler_stats.json`). No re-centering, re-scaling, or min-max normalization calculated on 2021 data is permitted.
2. **Climatological Prior:** Climatology residuals are referenced strictly to the frozen 2020 training climatology (`results/exploratory/b9_train_climatology.npz`).
3. **Model Weights:** Exactly four frozen candidates are evaluated without retraining or fine-tuning:

| Model Identifier | Architecture Description | Checkpoint / Config Path | Frozen SHA-256 Checksum |
| :--- | :--- | :--- | :--- |
| **Certified B8** | Spatiotemporal Embedding Network | `results/exploratory/b8_checkpoint.pt` | `c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30` |
| **Exploratory B10** | Deep Monotonicity-Regularized Residual Model | `results/exploratory/b10_checkpoint.pt` | `70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576` |
| **Locked Hybrid D1** | Depth-Wise Blended Ensemble ($\vec{\alpha}$) | `results/exploratory/hybrid_d1_locked_config.json` | `46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63` |
| **Exploratory B11** | Unified Dual-Branch Shared Backbone | `results/exploratory/b11_checkpoint.pt` | `4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3` |

### Locked Blending Schedule $\vec{\alpha}$ for Hybrid D1
Hybrid D1 predictions are generated by depth-wise blending of Certified B8 ($\hat{y}_{B8}$) and Exploratory B10 ($\hat{y}_{B10}$):
$$\hat{y}_{D1}(d) = (1 - \alpha_d) \hat{y}_{B8}(d) + \alpha_d \hat{y}_{B10}(d)$$
with locked depth schedule:
$$\vec{\alpha} = [0.0, 0.0, 0.0, 0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]$$

---

## 6. Authoritative Evaluation Protocol & Statistical Standards

### Primary & Secondary Accuracy Metrics
* **Depth-Wise RMSE, MAE, Bias:** Evaluated individually at each of the 15 depth tiers.
* **Overall Unweighted RMSE:** Unweighted arithmetic mean across all 15 depth RMSE values:
  $$\text{RMSE}_{\text{unweighted}} = \frac{1}{15} \sum_{d=1}^{15} \text{RMSE}(d)$$
* **Pooled Global RMSE:** Root mean squared error computed over all valid $(t, d, y, x)$ elements simultaneously.
* **Regional Disaggregation:** Metrics stratified for Arabian Sea vs. Bay of Bengal.

### Vertical Monotonicity & Interface Continuity
* **Inversion Rate (%):** Percentage of adjacent depth pairs between $105\text{ m}$ and $1000\text{ m}$ exhibiting unphysical temperature inversions ($\theta_{d+1} > \theta_d$).
* **Interface Continuity ($31.8\text{ m} \to 45.4\text{ m}$):** Step RMSE, step bias, and transition inversion percentage across the blending threshold.

### Thermal Regime Classification (6 Regimes)
Predictions and targets are categorized into 6 distinct oceanographic thermal regimes:
1. Regime 1 (Abyssal Cold): $\theta \le 6.0^\circ\text{C}$
2. Regime 2 (Deep Thermocline): $6.0^\circ\text{C} < \theta \le 12.0^\circ\text{C}$
3. Regime 3 (Lower Thermocline): $12.0^\circ\text{C} < \theta \le 18.0^\circ\text{C}$
4. Regime 4 (Core Thermocline): $18.0^\circ\text{C} < \theta \le 24.0^\circ\text{C}$
5. Regime 5 (Upper Thermocline): $24.0^\circ\text{C} < \theta \le 28.0^\circ\text{C}$
6. Regime 6 (Warm Surface Layer): $\theta > 28.0^\circ\text{C}$

Metrics include 6x6 confusion matrices (verifying exact integer column/row totals), Macro-F1 score, and Cohen's Kappa ($\kappa$).

### Paired Spatiotemporal Block Bootstrap Protocol
To account for spatiotemporal autocorrelation and rigorously verify empirical significance against Certified B8:
* **Block Unit:** Contiguous 7-calendar-day blocks across the entire domain.
* **Number of Bootstrap Resamples:** $B = 1,000$ resamples with replacement.
* **Random Seed:** Strictly fixed at `seed=42`.
* **Empirical Exceedance Rule:** Non-parametric empirical $p$-value calculated as:
  $$p_{\text{emp}} = \frac{1}{B} \sum_{b=1}^B \mathbb{I}\left( \Delta \text{RMSE}^{(b)} \ge 0 \right)$$
* **Finite-Resolution Precision Rule:** In accordance with the 2019 Methods Correction, when 0 out of 1,000 resamples exceed zero, the result **must** be reported as $p < 0.001$, avoiding unsubstantiated asymptotic Gaussian claims ($p < 10^{-6}$).
* **Confidence Intervals:** 95% bootstrap confidence intervals ($2.5\text{th}$ to $97.5\text{th}$ percentiles) reported distinctly from $p$-values.

---

## 7. Direct ARGO In-Situ Matchup Protocol

Following the discovery of GLORYS reanalysis biases during the 2019 audit:
1. All valid in-situ ARGO float profiles within the spatial domain and 2021 temporal horizons will be queried from Coriolis / IFREMER.
2. Profiles will be quality-flag filtered (QC flags 1 and 2 only).
3. Horizontal collocation radius: $\pm 0.125^\circ$ ($27.7\text{ km}$).
4. Temporal collocation window: $\pm 12\text{ hours}$.
5. Vertical interpolation: ARGO continuous temperature profiles linearly interpolated to the exact 15 standard depths.
6. Direct model-vs-ARGO comparisons will be computed independently from GLORYS reanalysis, reporting raw in-situ RMSE and bias for B8, B10, Hybrid D1, and B11.
