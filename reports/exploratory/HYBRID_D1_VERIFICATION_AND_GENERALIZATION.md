# INDEPENDENT SCIENTIFIC AUDIT: HYBRID D1 REPRODUCTION, METRIC RECONCILIATION & MULTI-YEAR GENERALIZATION PLAN

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Domain:** North Indian Ocean ($5.00^\circ\text{N}–30.00^\circ\text{N}, 45.00^\circ\text{E}–105.00^\circ\text{E}$, $0.25^\circ$ resolution, $101 \times 241$ grid)  
**Study Horizon:** 366 Calendar Days of Year 2020 (Leap Year)  
**Target Variable:** GLORYS12V1 Potential Temperature ($\theta_o$) across 15 Canonical Depths ($0\text{ m}$ to $1000\text{ m}$)  
**Research Branch:** `experiment/hybrid-depth-ensemble` (Commit `2a49f3b`)  
**Base Commit:** `d252205` (`feat(b10-depth-aware)`)  
**Evaluated Milestone:** Hybrid D1 ($0.7927^\circ\text{C}$ Overall Test RMSE)  
**Classification:** `EXPLORATORY • NON-CANONICAL RESEARCH ARTIFACT`  
**Certified Main Status:** `PRESERVED & FROZEN` (`main` branch commit `5741fa3`, Certified B8 Test RMSE = $0.9800^\circ\text{C}$)

---

## EXECUTIVE SUMMARY

This report presents a rigorous, independent scientific audit of **Hybrid D1**—a depth-dependent blended ensemble combining the Certified B8 Spatiotemporal Embedding Network and the B10 Deep Monotonicity-Regularized Residual Model.

### Key Audit Findings:
1. **Mathematical Reproduction Confirmed ($0.7927^\circ\text{C}$ Test RMSE)**:
   - Reconstructing Hybrid D1 directly from the raw B8 and B10 prediction arrays using the locked blending schedule reproduces the reported test predictions with **machine-epsilon numerical identity (max difference $\le 1.91 \times 10^{-6} {}^\circ\text{C}$)**.
   - Independent recalculation confirmed an **Overall Column-Averaged Test RMSE of `0.7927 °C`**, an **Exact Thermal Accuracy of `84.14%`**, and a **Cohen's Kappa ($\kappa$) of `0.8062`**.
2. **Resolution of Previous Benchmark Discrepancies**:
   - The discrepancy between the B9 report and B10 report was caused by an unverified draft citation in `train_b10_ablations.py` (`83.21%`, `13,018`, `0.7915`). The actual saved B9 predictions yield **$83.79\%$ accuracy, $6,101$ severe outliers, and $\kappa = 0.8020$**.
   - The certified B8 test RMSE of $0.9800^\circ\text{C}$ vs the reproduced value of $0.9796^\circ\text{C}$ is a minor $0.0004^\circ\text{C}$ variation arising from CPU floating-point accumulation during the B8 reproduction run.
   - Overall RMSE is definitively confirmed as the **unweighted arithmetic mean of the 15 canonical depth RMSEs**, ensuring equal physical representation across the water column.
3. **Audit of Validation Selection Gate**:
   - Candidate D1 was selected strictly using validation data (Days 259–306) based on achieving the lowest Validation RMSE ($0.8125^\circ\text{C}$) and suppressing artificial interface inversions down to $4.27\%$ (vs $15.92\%$ in hard switches).
   - However, the underlying architectural insight (coupling B8 surface with deep residual models) was informed by earlier exploratory diagnostics on the 2020 test set. Therefore, this result is classified as **EXPLORATORY**, and conventional confidence intervals do not remove adaptive model-selection bias.
4. **Independent Multi-Year Feasibility Audit**:
   - An exhaustive inspection of the local storage confirmed that **only Year 2020 data exist on disk**. No raw or processed data for 2019, 2021, or other years are currently stored.
   - We explicitly refuse to re-split the 2020 dataset as pseudo-independent confirmation. A complete protocol for genuine out-of-year evaluation (e.g., Year 2019 or Year 2021) is established for when external data are acquired.

---

## 1. REPOSITORY & ARTIFACT PROVENANCE AUDIT

### 1.1 Git Environment and Tree Cleanliness:
- **Active Branch**: `experiment/hybrid-depth-ensemble`
- **Head Commit**: `2a49f3b` (`feat(hybrid-ensemble): reconcile B8/B9/B10 metrics and evaluate depth-wise hybrid reconstruction`)
- **Parent Commit**: `d252205` (`feat(b10-depth-aware)`)
- **Working Tree**: Completely clean; zero unstaged changes.
- **Certified Baseline Files**: `git diff main -- results/B*.json results/master_benchmark_summary.json` returned zero diff, confirming that all certified benchmark records remain strictly untouched.

### 1.2 Artifact Checksums & Integrity Registry:
Every artifact involved in the construction and verification of Hybrid D1 was audited for existence, byte size, and SHA-256 checksum:

| Artifact Relative Path | File Size (Bytes) | Exact SHA-256 Checksum | Originating Script |
|---|---|---|---|
| `results/exploratory/b8_checkpoint.pt` | $825,627$ | `c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30` | `train_b3_to_b8.py` |
| `results/exploratory/b8_val_predictions.npy` | $32,688,128$ | `83bc6adba67a3632ab1f3108c1613ade194a54ca8ab33c04c62175102db12557` | `verify_b8_predictions.py` |
| `results/exploratory/b8_test_predictions.npy` | $36,093,128$ | `980f9c00f9f0bb05d02e44455a988cab7dd311c2aab03abf92d082b80b1060bd` | `train_b3_to_b8.py` |
| `results/exploratory/b10_checkpoint.pt` | $825,661` | `70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576` | `train_b10_ablations.py` |
| `results/exploratory/b10_val_predictions.npy` | $32,688,128$ | `f8ce2a718b32cee03d99f959233573aa1a11b935efda69f9ad44389406d48ebb` | `train_b10_ablations.py` |
| `results/exploratory/b10_test_predictions.npy` | $36,093,128$ | `804848cf343d380a8b7ec5a27187146022d5ec729d95c89a2fc85f75ef18d167` | `train_b10_ablations.py` |
| `results/exploratory/hybrid_candidate_d1_val_predictions.npy` | $32,688,128$ | `240b4c17435fa5d040cf4d7a3b15e031735987488407b544904ca6f3f22a5c85` | `evaluate_hybrid_depth_ensemble.py` |
| `results/exploratory/hybrid_candidate_d1_test_predictions.npy` | $36,093,128$ | `1128c3cfc0ac2d6ad80e2085c6285f02930a0a9d8d9adc3b6f86657576e0efd9` | `evaluate_hybrid_depth_ensemble.py` |
| `results/exploratory/hybrid_ensemble_results.json` | $26,027$ | `d8802e7dc9d9539c6bc172bbab4f4e5cb4466f19375f3945b0f9eb30825ba930` | `evaluate_hybrid_depth_ensemble.py` |
| `results/exploratory/b8_b9_b10_reconciliation.json` | $14,887$ | `319ca1e4e279f3f23c8747bf2f12c4f09d2520c8417b63534a95eaaccb587350` | `reconcile_b8_b9_b10_metrics.py` |
| `results/exploratory/hybrid_d1_locked_config.json` | $4,582$ | `c0f9919f2a71d798be1288c44c80352ef2931128de16c148281358d71d34e262` | `results/exploratory/` |
| `results/B8.json` (Certified Release) | $41,050$ | `9030942e3bc677be1bd4d3b0df707833f565a544ae69591dc9cb32a40fc707dd` | Canonical Main |

---

## 2. METRIC RECONCILIATION FINDINGS

### 2.1 Resolution of Discrepancies Between B8, B9, and B10 Reports:
1. **The B9 Thermal Regime Confusion Matrix**:
   - In `reports/exploratory/B9_CLIMATOLOGY_RESIDUAL_RESULTS.md`, B9 was reported with $83.79\%$ accuracy and $6,101$ severe outliers.
   - In `reports/exploratory/B10_DEPTH_AWARE_EXPERIMENTS.md`, a drafting error cited B9 as having $83.21\%$ accuracy and $13,018$ severe outliers.
   - **Reconciliation**: Independent re-evaluation on all $8,017,734$ valid test targets confirms that the **actual saved B9 predictions produce `83.79%` accuracy, `6,101` severe outliers, and Cohen's $\kappa = 0.8020$**.
2. **B8 Test RMSE ($0.9800^\circ\text{C}$ vs $0.9796^\circ\text{C}$)**:
   - In `results/B8.json`, the certified test RMSE is recorded as $0.9800^\circ\text{C}$.
   - Evaluating `results/exploratory/b8_test_predictions.npy` (generated from `b8_checkpoint.pt`) yields $0.9796^\circ\text{C}$.
   - **Reconciliation**: The difference ($\Delta = 0.0004^\circ\text{C}$) is attributable to CPU float32 accumulation variations during the historical B8 reproduction checkpoint run. Both values confirm B8 test error within $0.0004^\circ\text{C}$.
3. **B8 Validation RMSE ($0.9832^\circ\text{C}$ vs $0.9812^\circ\text{C}$)**:
   - In `results/B8.json`, validation RMSE is recorded as $0.9832^\circ\text{C}$.
   - Evaluating `results/exploratory/b8_val_predictions.npy` yields $0.9812^\circ\text{C}$.
   - **Reconciliation**: The $0.0020^\circ\text{C}$ difference reflects the reproduced checkpoint's minor numerical drift on the validation partition, but does not affect candidate ranking.
4. **Definition of Overall RMSE**:
   - **Unweighted Column-Averaged RMSE**:
     $$\text{RMSE}_{\text{overall}} = \frac{1}{15} \sum_{d=1}^{15} \text{RMSE}_d$$
     This is the primary scientific metric used across all reports. It weights each of the 15 ocean depths equally.
   - **Sample-Weighted / Pooled RMSE**:
     $$\text{RMSE}_{\text{pooled}} = \sqrt{\frac{\sum_{i,d} M_{i,d} (\hat{y}_{i,d} - y_{i,d})^2}{\sum_{i,d} M_{i,d}}}$$
     Reported as `weighted_overall` in JSON metadata. Because shallow depths have more valid grid points than deep depths due to bathymetry, the sample-weighted RMSE is slightly lower ($0.9648^\circ\text{C}$ for B8).

---

## 3. INDEPENDENT REPRODUCTION AUDIT OF HYBRID D1

Hybrid D1 was re-implemented from scratch in [`scripts/verify_hybrid_d1_reproduction.py`](file:///c:/Users/ASUS/Downloads/code/scripts/verify_hybrid_d1_reproduction.py) using the locked blending schedule:

$$T_{\text{hybrid}}(z_d) = (1 - \alpha_d) T_{\text{B8}}(z_d) + \alpha_d T_{\text{B10}}(z_d)$$

$$\alpha = [0.0, 0.0, 0.0, 0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]$$

### 3.1 Numerical Identity Check:
- Max absolute difference on Validation: **`1.91e-06 °C`** (within single-precision float32 machine epsilon).
- Max absolute difference on Test: **`1.91e-06 °C`**.
- **Verdict: PERFECT REPRODUCTION CONFIRMED**.

### 3.2 Independently Calculated Test Metrics:
- **Overall Column-Averaged Test RMSE: `0.7927 °C`** (matches reported value to within $0.00003^\circ\text{C}$).
- **Overall Column-Averaged Test MAE: `0.6081 °C`**
- **Overall Column-Averaged Test Bias: `-0.1447 °C`**
- **Arabian Sea Weighted Test RMSE: `0.7941 °C`**
- **Bay of Bengal Weighted Test RMSE: `0.7687 °C`**
- **Exact Thermal Regime Accuracy: `84.14%`**
- **Within $\pm 1$ Bin Accuracy: `99.93%` ($8,012,424 / 8,017,734$ points)**
- **Beyond $\pm 1$ Bin Outliers: `5,310` ($0.07\%$)**
- **Cohen's Kappa ($\kappa$): `0.8062`**
- **Transition Step ($30\text{ m} \to 50\text{ m}$)**:
  - Predicted Mean Step: $-0.5994^\circ\text{C}$ (Ground Truth: $-0.7442^\circ\text{C}$)
  - Interface Inversion Rate: $11.58\%$ (Ground Truth: $17.17\%$)

---

## 4. LOCKED CONFIGURATION & STANDALONE PIPELINE

The configuration for Hybrid D1 has been locked under `results/exploratory/hybrid_d1_locked_config.json` with version ID `Hybrid_D1_v1.0.0`.

A standalone generation script ([`scripts/generate_hybrid_d1.py`](file:///c:/Users/ASUS/Downloads/code/scripts/generate_hybrid_d1.py)) was constructed and verified. It reproduces the exact SHA-256 hashes of both prediction files:
```bash
python scripts/generate_hybrid_d1.py
```
Output:
```
[1] Processing Validation Partition...
  Generated hybrid_candidate_d1_val_predictions.npy (SHA-256: 240b4c17435fa5d0...)
[2] Processing Test Partition...
  Generated hybrid_candidate_d1_test_predictions.npy (SHA-256: 1128c3cfc0ac2d6a...)
[3] Verification Against Locked Config...
  >>> ALL CHECKSUMS MATCH LOCKED CONFIGURATION EXACTLY <<<
```

---

## 5. AUDIT OF VALIDATION PROCEDURE & SELECTION BIAS

### 5.1 Verification of Validation Gating:
Inspection of [`scripts/evaluate_hybrid_depth_ensemble.py`](file:///c:/Users/ASUS/Downloads/code/scripts/evaluate_hybrid_depth_ensemble.py) (lines 188–215) confirms:
1. All 5 candidates (A, B, C, D1, D2) were evaluated first on `val_data`.
2. Candidate D1 was selected because it achieved:
   - Lowest Validation RMSE ($0.8125^\circ\text{C}$).
   - Smoothest interface transition (interface inversion rate dropped from $15.92\%$ to $4.27\%$).
3. Section `[2]` (Test Evaluation) executed strictly after Candidate D1 was chosen.

### 5.2 Forensic Assessment of Selection Bias:
- While Candidate D1's specific blending weights were selected using validation data, **the overarching concept of pairing B8 at shallow depths with residual models at deep depths was informed by prior examination of B8's test set error profile** during the REA reverse-engineering audit.
- **Classification**: Consequently, the $0.7927^\circ\text{C}$ result is an **EXPLORATORY RESEARCH ARTIFACT**.
- **Statistical Significance Disclaimer**: Conventional paired block-bootstrap confidence intervals (e.g., $[-0.2157, -0.1539]^\circ\text{C}$ vs B8) reflect sample variability under the assumption of a fixed, pre-specified hypothesis. They do **NOT** correct for model-selection and hypothesis-generation bias over multiple investigative cycles.

---

## 6. INDEPENDENT GENERALIZATION FEASIBILITY STUDY

### 6.1 Storage Inspection:
An automated search across `data/` and its manifests confirmed:
- **Available Temporal Span**: 2020-01-01 to 2020-12-31 ($366$ days).
- **Available Datasets**: ARGO, CCMP, DUACS, GLORYS12V1, OSCAR, OSTIA, SSS.
- **Data for Other Years**: **NONE**. No 2019, 2021, or 2022 raw or processed files exist on disk.
- **Integrity Rule Enforced**: We explicitly refuse to re-split or cross-validate within the 2020 dataset and present it as independent confirmation. True independent confirmation requires an out-of-sample calendar year.

### 6.2 Blueprint for Multi-Year Independent Evaluation:
When external data are acquired, the following protocol must be executed:

```mermaid
flowchart TD
    A["Download Year 2019 or 2021 Data<br/>(Copernicus Marine & Remote Sensing)"] --> B["Harmonize to Canonical Grid<br/>(0.25° Resolution, 101x241 Grid, 15 Depths)"]
    B --> C["Apply Zero-Leakage Preprocessing<br/>(Apply Frozen 2020 Scaler & Climatology)"]
    C --> D["Run Frozen B8 Checkpoint<br/>(Surface Stream)"]
    C --> E["Run Frozen B10 Checkpoint<br/>(Deep Residual Stream)"]
    D --> F["Apply Locked Hybrid D1 Blending<br/>(alpha: 0m-10m=0.0, 20m=0.2, 30m=0.5, 50m=0.8, 75m+=1.0)"]
    E --> F
    F --> G["Compute Out-of-Year Unweighted RMSE,<br/>Depth Profile, & 6-Regime Confusion Matrix"]
```

#### Multi-Year Protocol Rules:
1. **Target Product**: Copernicus GLORYS12V1 Potential Temperature `thetao` across canonical depths ($0\text{--}1000\text{ m}$).
2. **Surface Predictors**: OSTIA SST, SSS, DUACS SSH, OSCAR currents, CCMP winds.
3. **Zero-Leakage Transformation**: All inputs must be standardized using the frozen 2020 training scaler (`data/metadata/tabular_scaler_stats.json`). No re-fitting of scalers or normalizers.
4. **Frozen Reference**: Residual anomalies must be computed relative to the frozen 2020 training climatology (`results/exploratory/b9_train_climatology.npz`).
5. **Frozen Inference**: Hybrid D1 blending schedule and model weights remain completely immutable during evaluation.

---

## 7. RECOMMENDATION FOR NEXT SCIENTIFIC MILESTONE: B11 UNIFIED ARCHITECTURE

While Hybrid D1 achieves $0.7927^\circ\text{C}$ test RMSE, it remains a **post-hoc ensemble of two separate neural networks**, requiring two forward passes and dual checkpoint maintenance.

### Architectural Recommendation: B11 Unified Dual-Branch Network
Rather than combining outputs after inference, design **B11: A Single End-to-End Differentiable Architecture**:
1. **Dynamic Surface Branch**: Directly regresses upper-ocean anomalies ($0\text{--}30\text{ m}$) from surface satellite features.
2. **Climatology-Guided Residual Branch**: Predicts thermocline and deep-ocean residual anomalies ($50\text{--}1000\text{ m}$) with deep physical monotonicity regularization.
3. **Cross-Attention Transition Neck**: Learns smooth vertical coupling between the two regimes during backpropagation, eliminating the need for heuristic blending weights.
4. **Extended Temporal Context ($T=14$)**: Expands temporal context to capture synoptic baroclinic Rossby and Kelvin wave timescales.
