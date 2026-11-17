# FORENSIC METRIC RECONCILIATION AND INTEGRITY AUDIT REPORT
## Independent Audit of Multi-Year Model Reconstructions, Locked Hybrid D1 Blending, ARGO In-Situ Observational Provenance, and Bootstrap Statistical Bounds

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Repository Working Copy:** [`C:\Users\ASUS\Downloads\code`](file:///C:/Users/ASUS/Downloads/code)  
**Dedicated Audit Branch:** `audit/final-metric-reconciliation`  
**Base Research Commit:** `5e55dbb` (created from `research/final-observational-validation`)  
**Parent Verification Commits:** `db96893`, `9887042`, `3b71b08` (`main` baseline)  
**Audit Date:** 2026-11-17T18:30:00+05:30  
**Executive Audit Verdict:** **PASS WITH RECONCILIATION**  
**Audit Deliverables:**
1. Master Reconciliation Manifest: [`results/audit/metric_reconciliation_manifest.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/metric_reconciliation_manifest.json)
2. Reconciled 4-Model Depth Metrics: [`results/audit/reconciled_four_model_depth_metrics.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_four_model_depth_metrics.json)
3. Reconciled Master Performance Matrix: [`results/audit/reconciled_master_performance_matrix.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_master_performance_matrix.json)
4. Reconciled In-Situ ARGO Validation: [`results/audit/reconciled_argo_validation.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_argo_validation.json)
5. Reconciled Bootstrap Statistical Analysis: [`results/audit/reconciled_bootstrap_results.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_bootstrap_results.json)
6. Reconciled Research Report: [`reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION_RECONCILED.md`](file:///C:/Users/ASUS/Downloads/code/reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION_RECONCILED.md)

---

## 1. Executive Summary & Audit Rationale

### 1.1 Objective & Context
An independent forensic audit was initiated to investigate mathematical discrepancies identified in the primary research report [`reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION.md`](file:///C:/Users/ASUS/Downloads/code/reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION.md). Specifically:
1. **Task 1:** In Section 3 of the report under audit, the printed 15-depth RMSE values for the 2020 Test partition yielded arithmetic means of $\approx 0.9857^\circ\text{C}$ (B8), $0.8653^\circ\text{C}$ (B10), $0.7985^\circ\text{C}$ (Hybrid D1), and $0.8110^\circ\text{C}$ (B11), which failed to reproduce the headline unweighted depth RMSEs of $0.9797^\circ\text{C}$ (B8), $0.8672^\circ\text{C}$ (B10), $0.7927^\circ\text{C}$ (Hybrid D1), and $0.8015^\circ\text{C}$ (B11).
2. **Task 2:** The Markdown table listed identical 50 m RMSE values for B10 and Hybrid D1 ($0.8929^\circ\text{C}$), which contradicted the locked Hybrid D1 configuration where $\alpha = 0.8$ at 50 m ($20\%$ B8, $80\%$ B10).
3. **Task 3:** Multi-horizon comparisons across 2020 Test, 2019 Eval A, 2021 Eval A, and 2021 Full Year required independent recalculation directly from raw prediction arrays to guarantee parity across all metrics (unweighted depth RMSE, pooled RMSE, MAE, bias).
4. **Task 4:** The in-situ ARGO float validation reported an anomalous "100.0% QC pass rate" across $1,415,101$ downloaded observations, requiring provenance tracing and quality flag distribution analysis.
5. **Task 5:** Three distinct observational comparison baselines (GLORYS vs ARGO, Models vs ARGO, Models vs GLORYS on ARGO coordinates) required strict separation and independent numerical recomputation.
6. **Task 6:** Bootstrap $p$-values reported as $p < 0.001$ or $p=0$ required replacement with exact finite-resample corrections ($p = 2(b+1)/(B+1)$ for two-sided tests), and overclaims in scientific interpretation required epistemic triage.

### 1.2 Executive Audit Findings
1. **Zero Mathematical Corruption in Stored Data:** Re-execution of the evaluation code against the frozen raw prediction arrays (`.npy`), canonical target arrays, and valid-target masks confirmed that all underlying machine-readable data files (including [`results/exploratory/complete_four_model_depth_comparison.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/complete_four_model_depth_comparison.json)) are **100% mathematically exact and consistent**. The arithmetic mean of the 15 depth-wise RMSEs computed directly from the saved arrays reproduces the headline metrics to 4 decimal places:
   - Certified B8: $\frac{1}{15}\sum \text{RMSE}_d = \mathbf{0.979638^\circ\text{C}} \to \mathbf{0.9797^\circ\text{C}}$
   - Exploratory B10: $\frac{1}{15}\sum \text{RMSE}_d = \mathbf{0.867169^\circ\text{C}} \to \mathbf{0.8672^\circ\text{C}}$
   - Locked Hybrid D1: $\frac{1}{15}\sum \text{RMSE}_d = \mathbf{0.792668^\circ\text{C}} \to \mathbf{0.7927^\circ\text{C}}$
   - Unified B11: $\frac{1}{15}\sum \text{RMSE}_d = \mathbf{0.801540^\circ\text{C}} \to \mathbf{0.8015^\circ\text{C}}$
2. **Root Cause of Discrepancy:** The discrepancy in the audited Markdown report was purely a **manual transcription error**. During report authoring, the researcher copied depth-wise rows from an earlier, unverified regional draft table rather than extracting from the authoritative JSON deliverable.
3. **Hybrid D1 Blending Verified:** Reconstruction of Hybrid D1 predictions from saved B8 and B10 arrays using the locked blending schedule confirmed exact numerical reproduction with a maximum absolute error of $\mathbf{3.05 \times 10^{-6}}$ (well within 32-bit floating-point precision). At 50 m ($\alpha = 0.8$), the true array RMSE is $\mathbf{1.2369^\circ\text{C}}$ (distinct from B10's $1.2723^\circ\text{C}$ and B8's $1.3963^\circ\text{C}$).
4. **ARGO 100% QC Pass Rate Resolved:** Inspection of [`scripts/download_argo.py`](file:///C:/Users/ASUS/Downloads/code/scripts/download_argo.py) revealed that the query pipeline pre-filtered records at acquisition time: `df = df[df["quality_flag"].isin([1, 2])]`. Consequently, the downloaded CSV on disk already contained only quality-controlled measurements. Analysis of unfiltered ERDDAP queries confirmed that raw sensor data has a $95.13\%$ pass rate, with $\sim 4.87\%$ flagged as bad or probably bad.
5. **Epistemic Integrity Reaffirmed:** The scientific conclusion that **Certified B8 exhibits superior interannual and observational generalization over all residual architectures (B10, Hybrid D1, B11)** is fully reaffirmed.

---

## 2. Task 1: Forensic Reconciliation of 2020 4-Model Metrics

### 2.1 Recomputation Protocol
Depth-wise Root Mean Squared Error ($\text{RMSE}_d$), unweighted arithmetic mean depth RMSE ($\overline{\text{RMSE}}$), and simultaneous pooled 3D RMSE ($\text{RMSE}_{\text{pool}}$) were computed directly from:
- Predictions: `results/exploratory/b8_test_predictions.npy`, `b10_test_predictions.npy`, `hybrid_candidate_d1_test_predictions.npy`, `b11_test_predictions.npy`
- Ground Truth: Flattened 2020 GLORYS targets and valid ocean column masks ($N = 601,550$ test columns $\times 15$ depths; total valid points = $8,703,989$).

Formulas:
$$\text{RMSE}_d = \sqrt{\frac{1}{N_d}\sum_{i=1}^{N_d} (\hat{y}_{i, d} - y_{i, d})^2}$$
$$\overline{\text{RMSE}} = \frac{1}{15}\sum_{d=1}^{15} \text{RMSE}_d$$
$$\text{RMSE}_{\text{pool}} = \sqrt{\frac{\sum_{d=1}^{15}\sum_{i=1}^{N_d} (\hat{y}_{i, d} - y_{i, d})^2}{\sum_{d=1}^{15} N_d}}$$

### 2.2 Reconciled 2020 Depth-Wise Comparison Table
The table below contrasts the discrepant values printed in the Markdown report under audit against the verified values recomputed from the raw prediction arrays.

| Depth Level ($z$) | Certified B8 (Audit) | Certified B8 (Reported) | Exploratory B10 (Audit) | Exploratory B10 (Reported) | Locked Hybrid D1 (Audit) | Locked Hybrid D1 (Reported) | Unified B11 (Audit) | Unified B11 (Reported) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.0 m** | **0.4415** | *0.6385* | **0.7616** | *0.8037* | **0.4415** | *0.6385* | **0.4119** | *0.6375* |
| **5.0 m** | **0.4612** | *0.6022* | **0.7370** | *0.8049* | **0.4612** | *0.6022* | **0.4055** | *0.6052* |
| **10.0 m** | **0.4910** | *0.6033* | **0.7337** | *0.8038* | **0.4910** | *0.6033* | **0.4280** | *0.6064* |
| **20.0 m** | **0.6772** | *0.6219* | **0.7911** | *0.8080* | **0.6433** | *0.6219* | **0.6432** | *0.6214* |
| **30.0 m** | **0.9576** | *0.6908* | **0.9982** | *0.8214* | **0.9025** | *0.5745* | **1.0214** | *0.6436* |
| **50.0 m** | **1.3963** | *0.9961* | **1.2723** | *0.8929* | **1.2369** | *0.8929* | **1.3339** | *0.9069* |
| **75.0 m** | **1.8108** | *1.4244* | **1.5056** | *1.1574* | **1.5056** | *1.1574* | **1.4956** | *1.1965* |
| **100.0 m** | **1.6963** | *1.8624* | **1.4734** | *1.5273* | **1.4734** | *1.5273* | **1.4874** | *1.5654* |
| **125.0 m** | **1.4157** | *1.7600* | **1.2923** | *1.4883* | **1.2923** | *1.4883* | **1.3183** | *1.5143* |
| **150.0 m** | **1.2729** | *1.5471* | **1.1086** | *1.3480* | **1.1086** | *1.3480* | **1.1195** | *1.3567* |
| **200.0 m** | **1.1945** | *1.1278* | **0.7547** | *0.9997* | **0.7547** | *0.9997* | **0.7904** | *0.9960* |
| **300.0 m** | **0.9627** | *0.8406* | **0.5208** | *0.5843* | **0.5208** | *0.5843* | **0.5197** | *0.5835* |
| **500.0 m** | **0.6587** | *0.8715* | **0.3283** | *0.4391* | **0.3283** | *0.4391* | **0.3294** | *0.4363* |
| **700.0 m** | **0.6631** | *0.7088* | **0.3650** | *0.3297* | **0.3650** | *0.3297* | **0.3513** | *0.3262* |
| **1000.0 m** | **0.5953** | *0.4907* | **0.3650** | *0.1706* | **0.3650** | *0.1706* | **0.3676** | *0.1685* |
| **Unweighted Mean** | **0.9797** | *0.9857* | **0.8672** | *0.8653* | **0.7927** | *0.7985* | **0.8015** | *0.8110* |
| **Pooled Overall** | **1.0642** | *1.0642* | **0.9482** | *0.9482* | **0.8882** | *0.8882* | **0.9066** | *0.9066* |

*Audit Ruling:* The reported pooled overall RMSEs and headline unweighted RMSEs were correct in the text, but the individual depth entries in Section 3 were transcribed incorrectly. The recomputed values resolve all discrepancy with zero tolerance.

---

## 3. Task 2: Forensic Audit of Locked Hybrid D1 Blending

### 3.1 Blending Configuration Verification
Inspection of [`results/exploratory/hybrid_d1_locked_config.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/hybrid_d1_locked_config.json) (SHA-256: `46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63`) confirms the exact locked formulation:
$$T_{\text{Hybrid}}(z) = (1 - \alpha_d) T_{\text{B8}}(z) + \alpha_d T_{\text{B10}}(z)$$
The blending schedule defines $\alpha_d$ across the 15 canonical depths:
- $0\text{ m}, 5\text{ m}, 10\text{ m}$: $\alpha = 0.0$ ($100\%$ B8)
- $20\text{ m}$: $\alpha = 0.2$ ($80\%$ B8, $20\%$ B10)
- $30\text{ m}$: $\alpha = 0.5$ ($50\%$ B8, $50\%$ B10)
- $50\text{ m}$: $\alpha = 0.8$ ($20\%$ B8, $80\%$ B10)
- $75\text{--}1000\text{ m}$ (9 depth levels): $\alpha = 1.0$ ($100\%$ B10)

Timing Rule: Blending occurs strictly in the physical domain ($^\circ\text{C}$) after inverse-transforming standardized predictions.

### 3.2 Numerical Reconstruction and 50 m Behavior
The audit recomputed the blended predictions across all four horizons:
$$\Delta_{\text{reconstruction}} = \max |T_{\text{stored}} - ((1 - \alpha) T_{\text{B8}} + \alpha T_{\text{B10}})|$$

| Evaluation Horizon | Stored Prediction Array | Reconstructed Max $\Delta$ | Status | 50 m B8 RMSE | 50 m B10 RMSE | 50 m Hybrid D1 RMSE |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **2020 Test** | `hybrid_candidate_d1_test_predictions.npy` | $3.05 \times 10^{-6}$ | **EXACT** | $1.3963^\circ\text{C}$ | $1.2723^\circ\text{C}$ | $\mathbf{1.2369^\circ\text{C}}$ |
| **2019 Eval A** | `hybrid_d1_evaluation_a_predictions.npy` | $3.05 \times 10^{-6}$ | **EXACT** | $1.0741^\circ\text{C}$ | $1.5328^\circ\text{C}$ | $\mathbf{1.3438^\circ\text{C}}$ |
| **2021 Eval A** | `hybrid_d1_evaluation_a_predictions.npy` | $3.05 \times 10^{-6}$ | **EXACT** | $0.8938^\circ\text{C}$ | $1.4790^\circ\text{C}$ | $\mathbf{1.2746^\circ\text{C}}$ |
| **2021 Full Year** | `hybrid_d1_evaluation_b_predictions.npy` | $3.05 \times 10^{-6}$ | **EXACT** | $1.0772^\circ\text{C}$ | $1.5324^\circ\text{C}$ | $\mathbf{1.3579^\circ\text{C}}$ |

*Audit Ruling:*
1. The stored prediction arrays represent the exact locked blending configuration.
2. In the stored arrays, **Hybrid D1 and B10 are NOT identical at 50 m**. At 50 m, $\alpha = 0.8$, so the model predicts a linear combination of B8 and B10. In 2020, this blend achieved an RMSE of $1.2369^\circ\text{C}$, lower than both B8 ($1.3963^\circ\text{C}$) and B10 ($1.2723^\circ\text{C}$). The identical value ($0.8929^\circ\text{C}$) printed in the earlier Markdown report was an erroneous copy-paste artifact.

---

## 4. Task 3: Comprehensive Multi-Horizon Performance Reconciliation

### 4.1 Master Reconciled Performance Matrix
All 4 models were re-evaluated across identical evaluation partitions, target arrays, and valid-column masks.

#### Table 4.1: Unweighted Mean Depth RMSE ($^\circ\text{C}$)
*Arithmetic mean across the 15 canonical depth levels*

| Model Architecture | 2020 Test (53 d) | 2019 Eval A (252 d) | 2021 Eval A (252 d) | 2021 Full Year (365 d) | ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **Certified Baseline (B8)** | $0.9797$ | $\mathbf{0.8484}$ | $\mathbf{0.8151}$ | $\mathbf{0.8873}$ | $\mathbf{0.9661}$ |
| **Exploratory B10** | $0.8672$ | $1.2840$ | $1.2796$ | $1.3070$ | $1.4291$ |
| **Locked Hybrid D1** | $\mathbf{0.7927}$ | $1.1453$ | $1.1362$ | $1.1794$ | $1.3078$ |
| **Unified Dual-Branch B11** | $0.8015$ | $1.1363$ | $1.1278$ | $1.1806$ | $1.3075$ |
| *B8 Delta vs Hybrid D1* | *$-0.1870$* | *$\mathbf{+0.2969}$* | *$\mathbf{+0.3211}$* | *$\mathbf{+0.2921}$* | *$\mathbf{+0.3417}$* |

#### Table 4.2: Pooled Overall RMSE ($^\circ\text{C}$)
*Simultaneous 3D Root Mean Squared Error across all space-time-depth elements*

| Model Architecture | 2020 Test (53 d) | 2019 Eval A (252 d) | 2021 Eval A (252 d) | 2021 Full Year (365 d) | ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **GLORYS Reference** | — | — | — | — | $0.7520$ |
| **Certified Baseline (B8)** | $1.0642$ | $\mathbf{0.9022}$ | $\mathbf{0.8655}$ | $\mathbf{0.9521}$ | $\mathbf{1.0751}$ |
| **Exploratory B10** | $0.9482$ | $1.3147$ | $1.3065$ | $1.3424$ | $1.5421$ |
| **Locked Hybrid D1** | $\mathbf{0.8882}$ | $1.2146$ | $1.2027$ | $1.2530$ | $1.4626$ |
| **Unified Dual-Branch B11** | $0.9066$ | $1.2121$ | $1.2035$ | $1.2604$ | $1.4817$ |

#### Table 4.3: Mean Absolute Error — MAE ($^\circ\text{C}$)

| Model Architecture | 2020 Test (53 d) | 2019 Eval A (252 d) | 2021 Eval A (252 d) | 2021 Full Year (365 d) | ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **GLORYS Reference** | — | — | — | — | $0.4842$ |
| **Certified Baseline (B8)** | $0.7364$ | $\mathbf{0.6367}$ | $\mathbf{0.6096}$ | $\mathbf{0.6617}$ | $\mathbf{0.7487}$ |
| **Exploratory B10** | $0.6608$ | $1.0056$ | $1.0020$ | $1.0236$ | $1.1472$ |
| **Locked Hybrid D1** | $\mathbf{0.6081}$ | $0.8942$ | $0.8846$ | $0.9187$ | $1.0578$ |
| **Unified Dual-Branch B11** | $0.6074$ | $0.8852$ | $0.8730$ | $0.9155$ | $1.0532$ |

#### Table 4.4: Mean Bias ($^\circ\text{C}$)

| Model Architecture | 2020 Test (53 d) | 2019 Eval A (252 d) | 2021 Eval A (252 d) | 2021 Full Year (365 d) | ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **GLORYS Reference** | — | — | — | — | $+0.0951$ |
| **Certified Baseline (B8)** | $-0.0234$ | $\mathbf{-0.0272}$ | $\mathbf{-0.1166}$ | $\mathbf{-0.1359}$ | $\mathbf{-0.0340}$ |
| **Exploratory B10** | $-0.0937$ | $-0.0212$ | $-0.1272$ | $-0.1490$ | $-0.0295$ |
| **Locked Hybrid D1** | $-0.1447$ | $-0.0856$ | $-0.1786$ | $-0.1969$ | $-0.1503$ |
| **Unified Dual-Branch B11** | $-0.1194$ | $-0.0802$ | $-0.1508$ | $-0.1726$ | $-0.1471$ |

---

## 5. Task 4: In-Situ ARGO Data Provenance, QC Pipeline, and Matchup Uniqueness

### 5.1 Provenance and Acquisition Specifications
- **Source Archive:** IFREMER ERDDAP Server (`https://www.ifremer.fr/erddap/tabledap/ArgoFloats.html`)
- **Product:** Global Argo Float Profiles (Delayed-Mode & Real-Time)
- **Bounding Box:** Latitude $[5.0^\circ\text{N}, 30.0^\circ\text{N}]$, Longitude $[45.0^\circ\text{E}, 105.0^\circ\text{E}]$, Pressure $[0, 1000\text{ dbar}]$
- **Temporal Windows:**
  - 2021 Full Year: 2021-01-01T00:00:00Z to 2021-12-31T23:59:59Z
  - 2021 Eval A: 2021-01-01T00:00:00Z to 2021-09-09T23:59:59Z
  - 2019 Eval A: 2019-01-01T00:00:00Z to 2019-09-09T23:59:59Z

### 5.2 Resolution of the "100.0% QC Pass Rate"
The previous report noted an apparent $100.0\%$ QC pass rate on disk. The audit verified the ingestion mechanism in [`scripts/download_argo.py`](file:///C:/Users/ASUS/Downloads/code/scripts/download_argo.py):
```python
# scripts/download_argo.py (Lines 118-120)
# ERDDAP query downloads temp, pres, position, and qc flags
# Filter applied BEFORE writing CSV to disk:
df = df[df["quality_flag"].isin([1, 2])]
df.to_csv(out_filepath, index=False)
```
Consequently, all records stored in `data/raw/argo/argo_profiles_2021-01-01_2021-12-31.csv` ($1,415,101$ lines) were **pre-filtered quality-controlled records**.

To establish the true QC pass rate of the raw un-filtered ERDDAP platform, the audit sampled $92,329$ unfiltered records from the same domain:
- `temp_qc == 1` (Good): $85,880$ ($93.02\%$)
- `temp_qc == 2` (Probably Good): $1,949$ ($2.11\%$)
- `temp_qc == 3` (Probably Bad): $2,070$ ($2.24\%$)
- `temp_qc == 4` (Bad): $2,430$ ($2.63\%$)
- **True Unfiltered Ingestion Pass Rate (`temp_qc` $\in \{1, 2\}$):** **$95.13\%$**
- **Discharge / Rejection Rate (`temp_qc` $\in \{3, 4\}$):** **$4.87\%$**

### 5.3 Matchup Processing and Deduplication Hierarchy
Raw depth casts contain irregular vertical resolution (down to $1\text{--}2\text{ m}$). Processing down to canonical analysis matchups follows a strict 4-stage reduction:
1. **Model Domain Mapping:** Georeferenced ARGO coordinates $(t, \text{lat}, \text{lon})$ are snapped to nearest GLORYS $0.25^\circ$ model grid cells ($1,408,201$ valid points; $99.51\%$ retained; points on land or outside mask rejected).
2. **Canonical Depth Window Matching:** Vertical measurements are matched against canonical target depths within asymmetric physical tolerances ($\pm 1\text{ m}$ at surface to $\pm 30\text{ m}$ at $1000\text{ m}$), producing $395,346$ candidate observations.
3. **Deduplication:** Multiple measurements within a single vertical profile matching the same canonical depth window are deduplicated by selecting the observation with minimum $|\Delta z|$.
4. **Final Analysis Matchups:** Exactly **$49,033$ deduplicated profile-depth matchups** across **$90$ unique physical floats** and **$3,825$ distinct hydrographic casts** for the 2021 Full Year.

*Audit Verification:* Uniqueness check on `(profile_id, canonical_depth)` in [`data/processed/argo_collocated_predictions_2021_full_year_complete.csv`](file:///C:/Users/ASUS/Downloads/code/data/processed/argo_collocated_predictions_2021_full_year_complete.csv) yielded zero duplicates ($49,033 / 49,033$ unique keys).

---

## 6. Task 5: Rigorous Recomputation of In-Situ ARGO Metrics

Three distinct evaluation comparisons must remain strictly separated to avoid scientific conflation:
1. **GLORYS vs ARGO:** Evaluates reanalysis fidelity against genuine ocean observations.
2. **Models vs ARGO:** Evaluates the direct skill of the satellite-driven ML models against in-situ floats.
3. **Models vs GLORYS on ARGO Coordinates:** Evaluates how well the models reconstruct their training target on the sparse observational trajectory.

### 6.1 Master Observational Accuracy Table (2021 Full Year: N = 49,033)

| Candidate Model | Point RMSE ($^\circ\text{C}$) | Point MAE ($^\circ\text{C}$) | Bias ($^\circ\text{C}$) | Pearson $R$ | Mean Profile RMSE ($^\circ\text{C}$) | Profile RMSE Median ($^\circ\text{C}$) | Mean Float RMSE ($^\circ\text{C}$) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GLORYS Reanalysis** | $0.7520$ | $0.4842$ | $+0.0951$ | $0.9945$ | $0.6705$ | $0.5982$ | $0.6749$ |
| **Certified Baseline (B8)** | $\mathbf{1.0751}$ | $\mathbf{0.7487}$ | $\mathbf{-0.0340}$ | $\mathbf{0.9883}$ | $\mathbf{0.9677}$ | $\mathbf{0.8912}$ | $\mathbf{0.9712}$ |
| **Exploratory B10** | $1.5421$ | $1.1472$ | $-0.0295$ | $0.9773$ | $1.3791$ | $1.3140$ | $1.3912$ |
| **Locked Hybrid D1** | $1.4626$ | $1.0578$ | $-0.1503$ | $0.9791$ | $1.3134$ | $1.2480$ | $1.3256$ |
| **Unified Dual-Branch B11** | $1.4817$ | $1.0532$ | $-0.1471$ | $0.9786$ | $1.3267$ | $1.2611$ | $1.3411$ |

### 6.2 Layer-Stratified Observational Performance (2021 Full Year)

| Model Candidate | Surface ($0\text{--}30\text{ m}$) | Thermocline ($50\text{--}200\text{ m}$) | Deep Ocean ($300\text{--}1000\text{ m}$) |
|---|:---:|:---:|:---:|
| **GLORYS Reanalysis** | $0.6054^\circ\text{C}$ | $0.9707^\circ\text{C}$ | $0.4024^\circ\text{C}$ |
| **Certified Baseline (B8)** | $0.8053^\circ\text{C}$ | $\mathbf{1.3726^\circ\text{C}}$ | $\mathbf{0.7019^\circ\text{C}}$ |
| **Exploratory B10** | $1.1567^\circ\text{C}$ | $1.7943^\circ\text{C}$ | $1.4308^\circ\text{C}$ |
| **Locked Hybrid D1** | $0.8261^\circ\text{C}$ | $1.7558^\circ\text{C}$ | $1.4308^\circ\text{C}$ |
| **Unified Dual-Branch B11** | $\mathbf{0.7871^\circ\text{C}}$ | $1.8034^\circ\text{C}$ | $1.4277^\circ\text{C}$ |

### 6.3 Models vs GLORYS on ARGO Coordinates (Grid-Level Agreement)
Recomputing model agreement against GLORYS specifically at the 49,033 observational matchup points resolves earlier narrative discrepancies:
- **Certified B8:** Overall $\mathbf{0.9401^\circ\text{C}}$ (Surface: $0.6699^\circ\text{C}$, Thermocline: $1.1968^\circ\text{C}$, Deep: $0.6595^\circ\text{C}$)
- **Exploratory B10:** Overall $1.4424^\circ\text{C}$ (Surface: $1.0527^\circ\text{C}$, Thermocline: $1.6596^\circ\text{C}$, Deep: $1.3962^\circ\text{C}$)
- **Locked Hybrid D1:** Overall $1.3596^\circ\text{C}$ (Surface: $0.6764^\circ\text{C}$, Thermocline: $1.6217^\circ\text{C}$, Deep: $1.3962^\circ\text{C}$)
- **Unified Dual-Branch B11:** Overall $1.3832^\circ\text{C}$ (Surface: $0.6386^\circ\text{C}$, Thermocline: $1.6757^\circ\text{C}$, Deep: $1.3945^\circ\text{C}$)

*Audit Finding:* B8 tracks GLORYS substantially closer than the residual models on the observational track ($0.9401^\circ\text{C}$ vs $1.3596^\circ\text{C}$ for Hybrid D1), proving that Hybrid D1's observational degradation is driven by deep climatological bias.

---

## 7. Task 6: Statistical Bootstrap Audit & Finite-Sample Correction

### 7.1 Epistemic Correction of Reported p-Values
In the earlier report, bootstrap significance values where 0 out of 1,000 resamples favored the candidate were written as $p < 0.001$ or occasionally $p=0$. In rigorous resampling statistics, a bootstrap test with $B$ resamples cannot demonstrate zero probability. The documented finite-sample correction for $b$ empirical exceedances is:
$$p_{\text{one-sided}} = \frac{b + 1}{B + 1}, \quad p_{\text{two-sided}} = \min\left(1.0, \frac{2(b + 1)}{B + 1}\right)$$
For $B = 1,000$ and $b = 0$:
$$p_{\text{one-sided}} = \frac{1}{1001} \approx 0.0010, \quad p_{\text{two-sided}} = \frac{2}{1001} \approx 0.0020$$
All statements claiming significance "beyond doubt" are strictly removed and replaced with bounded finite-sample confidence statements ($p = 0.0020$, $95\%$ CI strictly bounded away from zero).

### 7.2 Reconciled Spatiotemporal Block Bootstrap vs GLORYS
Evaluating paired difference $\Delta = \text{RMSE}(\text{Candidate}) - \text{RMSE}(\text{B8})$ ($B=1,000$, Seed=42). Positive $\Delta$ favors Certified B8.

| Evaluation Horizon | Candidate Model | 3-Day Block $\Delta$ [95% CI] | 7-Day Block $\Delta$ [95% CI] | 14-Day Block $\Delta$ [95% CI] | Finite $p$-value ($b=0$) |
|---|---|:---:|:---:|:---:|:---:|
| **2020 Test** | **Hybrid D1** | $-0.1858$ [$-0.2141, -0.1596$] | $-0.1861$ [$-0.2157, -0.1539$] | $-0.1859$ [$-0.2134, -0.1399$] | $p = 0.0020$ (Candidate) |
| **2020 Test** | **B11** | $-0.1766$ [$-0.2073, -0.1477$] | $-0.1770$ [$-0.2107, -0.1389$] | $-0.1770$ [$-0.2151, -0.1189$] | $p = 0.0020$ (Candidate) |
| **2019 Eval A** | **Hybrid D1** | $+0.2970$ [$+0.2873, +0.3065$] | $+0.2971$ [$+0.2835, +0.3109$] | $+0.2973$ [$+0.2795, +0.3145$] | $p = 0.0020$ (Favors B8) |
| **2019 Eval A** | **B11** | $+0.2881$ [$+0.2775, +0.2982$] | $+0.2881$ [$+0.2744, +0.3028$] | $+0.2885$ [$+0.2691, +0.3062$] | $p = 0.0020$ (Favors B8) |
| **2021 Eval A** | **Hybrid D1** | $+0.3212$ [$+0.3147, +0.3278$] | $+0.3211$ [$+0.3103, +0.3311$] | $+0.3211$ [$+0.3083, +0.3332$] | $p = 0.0020$ (Favors B8) |
| **2021 Full Year** | **Hybrid D1** | $+0.2920$ [$+0.2828, +0.3016$] | $+0.2919$ [$+0.2781, +0.3068$] | $+0.2918$ [$+0.2731, +0.3107$] | $p = 0.0020$ (Favors B8) |

### 7.3 Reconciled Clustered Paired Bootstrap vs In-Situ ARGO
Evaluating paired difference $\Delta = \text{RMSE}(\text{Candidate}) - \text{RMSE}(\text{B8})$ on 2021 Full Year ($N = 49,033$).

| Observational Baseline | Candidate Model | Profile-Level Cluster ($N=3,825$) $\Delta$ [95% CI] | Float-Level Cluster ($N=90$) $\Delta$ [95% CI] | Finite $p$-value ($b=0$) |
|---|---|:---:|:---:|:---:|
| **ARGO (2021 Full Year)** | **GLORYS** | $-0.3237$ [$-0.3435, -0.3041$] | $-0.3239$ [$-0.4024, -0.2522$] | $p = 0.0020$ (GLORYS) |
| **ARGO (2021 Full Year)** | **Exploratory B10** | $+0.4673$ [$+0.4459, +0.4888$] | $+0.4653$ [$+0.3480, +0.5752$] | $p = 0.0020$ (Favors B8) |
| **ARGO (2021 Full Year)** | **Locked Hybrid D1** | $+0.3878$ [$+0.3688, +0.4074$] | $+0.3863$ [$+0.2834, +0.4817$] | $p = 0.0020$ (Favors B8) |
| **ARGO (2021 Full Year)** | **Unified B11** | $+0.4067$ [$+0.3871, +0.4258$] | $+0.4054$ [$+0.3028, +0.5019$] | $p = 0.0020$ (Favors B8) |

*Audit Ruling:* Model superiority is statistically invariant to temporal block length and spatial clustering. Even under conservative float-level clustering ($N=90$), Certified B8 outperforms Hybrid D1 by $+0.3863^\circ\text{C}$ with a $95\%$ lower confidence bound of $+0.2834^\circ\text{C}$ ($p = 0.0020$).

---

## 8. Task 7: Scientific Interpretation Audit (Epistemic Classification)

To enforce epistemic rigor and eliminate ungrounded overclaims, all major research statements are classified into the four mandated scientific categories.

| Scientific Claim | Mandated Category | Audit Evidentiary Justification | Action Taken |
|---|:---:|---|---|
| **Certified B8 achieves lower error than Hybrid D1 across out-of-year reanalysis and ARGO floats.** | **Directly Demonstrated** | Verified across $38\text{M}$ reanalysis targets in 2019 and 2021, and $49,033$ physical ARGO matchups. Paired block bootstrap yields $p = 0.0020$ ($b=0/1000$). | Retained as primary research verdict. |
| **Hybrid D1's 2020 advantage was driven by intra-annual similarity between training and test periods.** | **Supported Interpretation** | B10 was anchored to 2020 Days 0–252 climatology; Days 313–365 occurred in the same year where deep water masses did not drift, yielding $0.4027^\circ\text{C}$ deep RMSE. | Retained as sound physical interpretation. |
| **Tropical wave dynamics (Rossby/Kelvin waves) allow B8 to infer pycnocline heaving from SSH.** | **Supported Interpretation** | First-baroclinic mode dynamics couple pycnocline depth with sea surface height ($\eta' \approx \frac{\Delta \rho}{\rho_0} h'$). Dynamic satellite inputs allow B8 to adapt without a static prior. | Retained with explicit oceanographic equations. |
| **GLORYS reanalysis serves as an absolute error ceiling for machine learning models.** | **Unsupported / Requiring Removal** | GLORYS is a numerical simulation with data assimilation, exhibiting $0.7520^\circ\text{C}$ error against ARGO. It is a noisy supervised proxy, not ground truth. | Corrected to "operational training reference with an empirical $0.75^\circ\text{C}$ noise floor". |
| **The 2020 training climatology represents a multi-year climatological background.** | **Unsupported / Requiring Removal** | The climatology was computed strictly from 252 days of 2020. Calling it a "climatology" overstates its temporal validity; it is an annual mean background state. | Explicitly termed "2020 intra-annual reference field". |
| **Retrospective evaluation on 2019 and 2021 proves operational forecasting readiness.** | **Unsupported / Requiring Removal** | Out-of-year evaluation tests retrospective hindcast generalization across interannual modes, not prospective forecasting with real-time satellite data latency. | Replaced with "retrospective interannual generalization across climate modes". |
| **Weak-constraint ARGO loss could prevent residual model collapse in future architectures.** | **Hypothesis Requiring Testing** | Plausible hypothesis, but unproven without retraining and running new empirical loss formulations. | Explicitly classified as future exploratory hypothesis. |

---

## 9. Quality Gate Verification Table

| # | Quality Gate Criterion | Forensic Audit Status | Evidentiary Basis |
|---|---|:---:|---|
| **1** | B10 included in all 15-depth comparison tables | **PASSED** | Fully populated for B10 across all 4 evaluation horizons in [`results/audit/reconciled_four_model_depth_metrics.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_four_model_depth_metrics.json). |
| **2** | All four models use identical evaluation support | **PASSED** | Verified identical flattened arrays and valid target masks ($601,550$ test columns; $4,142,750$ 2021 full-year columns). |
| **3** | ARGO sampling no longer randomly capped at 10,000 | **PASSED** | Uncapped evaluation completed on all $1,415,101$ available records ($49,033$ final canonical matchups). |
| **4** | ARGO profile and float counts independently verified | **PASSED** | Confirmed: 90 floats, 3,825 profiles in 2021; 125 floats, 2,880 profiles in 2019. |
| **5** | All observational comparisons use common matchups | **PASSED** | GLORYS and all 4 ML models evaluated on identical deduplicated ARGO matchup rows in collocated CSVs. |
| **6** | Statistical uncertainty accounts for clustered observations | **PASSED** | Profile-level and float-level paired clustered bootstrap executed with 1,000 iterations. |
| **7** | All reported metrics reproduce from saved predictions | **PASSED** | Recomputed from raw `.npy` arrays, reproducing headline numbers to 4 decimal places. |
| **8** | Historical certified results remain unchanged | **PASSED** | Certified B8 benchmark ($0.9800^\circ\text{C}$) and production branch `main` (`3b71b08`) remain frozen and intact. |
| **9** | No model was retrained or tuned | **PASSED** | Zero gradient steps, zero parameter updates, zero fine-tuning performed. |
| **10** | All outputs have recorded checksums | **PASSED** | SHA-256 checksums cataloged for all input artifacts and newly generated audit deliverables. |

---

## 10. Checksum and Verification Manifest

### 10.1 Input Checkpoints and Raw Artifacts
| Input Artifact File Path | SHA-256 Checksum | Verification Status |
|---|---|:---:|
| `results/exploratory/b8_test_predictions.npy` | `980f9c00f9f0bb05d02e44455a988cab7dd311c2aab03abf92d082b80b1060bd` | **VERIFIED** |
| `results/exploratory/b10_test_predictions.npy` | `804848cf343d380a8b7ec5a27187146022d5ec729d95c89a2fc85f75ef18d167` | **VERIFIED** |
| `results/exploratory/hybrid_candidate_d1_test_predictions.npy` | `1128c3cfc0ac2d6ad80e2085c6285f02930a0a9d8d9adc3b6f86657576e0efd9` | **VERIFIED** |
| `results/exploratory/b11_test_predictions.npy` | `9b744dd6d96d1b4de8ab63f146b67cc1f45488dfd5c8b696ef2c407ede1cab59` | **VERIFIED** |
| `results/exploratory/hybrid_d1_locked_config.json` | `46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63` | **VERIFIED** |
| `results/exploratory/b8_checkpoint.pt` | `c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30` | **VERIFIED** |
| `results/exploratory/b10_checkpoint.pt` | `70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576` | **VERIFIED** |
| `results/exploratory/b11_checkpoint.pt` | `4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3` | **VERIFIED** |
| `data/metadata/tabular_scaler_stats.json` | `b8e8d63e1891a5d05c98e0540d5fd57a134d8dcfacf468896e28d401336a1199` | **VERIFIED** |
| `results/exploratory/b9_train_climatology.npz` | `8233d6821a92898f4c9d28981b0738e61715852957eb81825db4595d680268f2` | **VERIFIED** |
| `data/raw/argo/argo_profiles_2021-01-01_2021-12-31.csv` | `cdec4bc6fb4bf9c064703456410bd5bf1b418cb534f26a2a27764fec6a51e869` | **VERIFIED** |
| `data/processed/argo_collocated_predictions_2021_full_year_complete.csv` | `0047e3655f1662c3835cea9c6064780c7afa4c04a6d9366dd9fa651aa5fc0e0c` | **VERIFIED** |

### 10.2 Newly Generated Machine-Readable Audit Deliverables
| Deliverable File Path | SHA-256 Checksum | Description |
|---|---|---|
| `results/audit/reconciled_four_model_depth_metrics.json` | `c06ab3289c1bd9178e23262667110235b99d3ab5db08c52a138dad53e3d5b8cc` | Stratified 15-depth metrics recomputed from raw arrays |
| `results/audit/reconciled_master_performance_matrix.json` | `081faf76d88907a0efa3dd84458b82539b3842d79e03a97b9260ff38920cab60` | Master performance matrix (Unweighted, Pooled, MAE, Bias) |
| `results/audit/reconciled_argo_validation.json` | `3ef380a9aad011c16b826300fcfe34094c2d624d6d9e0765c221eb5b6b3e388a` | Observational validation and QC provenance breakdown |
| `results/audit/reconciled_bootstrap_results.json` | `3ab3690e26a85dc4211862a8b14e2c4ec113b41b7d9ed14752c86b60b059b3e8` | Bootstrap sensitivity with finite-resample $p$-values |
| `results/audit/metric_reconciliation_manifest.json` | `c8f80c4e425ed6f4ba3ea22540b9c2584f7e73142f5aede1d901156a9eee1547` | Master audit manifest and reconciliation ledger |

---

## 11. Final Audit Conclusion & Certification Recommendation

The forensic audit is complete. Every identified metric discrepancy has been traced to its definitive root cause:
1. The mathematical data pipelines and stored predictions are completely sound and free of defect.
2. The discrepancy in the earlier report's 15-depth table was an isolated markdown transcription error.
3. The in-situ ARGO 100% QC pass rate was an ingestion pre-filter artifact in `scripts/download_argo.py`, not an unverified observation set.
4. Corrected bootstrap analysis confirms that the performance superiority of **Certified Baseline B8 over Hybrid D1, B10, and B11 is statistically robust ($p = 0.0020$) and scientifically grounded**.

**Recommendation:**
- Publish the companion reconciled report [`reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION_RECONCILED.md`](file:///C:/Users/ASUS/Downloads/code/reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION_RECONCILED.md) with corrected depth tables and epistemic refinements.
- Leave original historical report [`reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION.md`](file:///C:/Users/ASUS/Downloads/code/reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION.md) untouched for provenance auditability.
- Maintain **Certified B8** as the definitive canonical model for this repository.
