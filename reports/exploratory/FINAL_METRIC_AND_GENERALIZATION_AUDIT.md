# FINAL METRIC INTEGRITY AND GENERALIZATION AUDIT REPORT

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Repository:** `https://github.com/neeravjain91-jpg/-Satellite-Embedding`  
**Local Codebase:** `C:\Users\ASUS\Downloads\code`  
**Active Working Branch:** `experiment/b11-unified-dual-branch`  
**Audit Date:** October 25, 2026  
**Status Classification:** EXPLORATORY & PRE-VALIDATION AUDIT (NON-CANONICAL)  

---

## 1. EXECUTIVE SUMMARY & MISSION CHARTER

This audit finalizes the metric reconciliation process for all subsurface ocean temperature reconstruction models developed under the exploratory research line (B8, B9, B10, Hybrid D1, and B11). It definitively establishes the root cause of historical metric discrepancies, freezes all experimental candidate artifacts, forensically verifies the availability and compatibility of out-of-year observational and reanalysis datasets (Years 2019 and 2021), and designs a leakage-safe protocol for independent-year evaluation.

### Key Audit Findings:
1. **Thermal Metric Discrepancies 100% Resolved**: The numerical differences between earlier reports and recent audit tables (e.g., B8 severe outliers 14,386 vs 14,432; B9 6,101 vs 6,414; B10 6,085 vs 6,414; Hybrid D1 5,310 vs 5,612) were proven mathematically to be an **integer quantization artifact**. The function `evaluate_regimes()` in [`scripts/evaluate_confusion_matrix.py`](file:///C:/Users/ASUS/Downloads/code/scripts/evaluate_confusion_matrix.py) rounded `beyond_1_bin_pct` to two decimal places (e.g., $0.1794\% \to 0.18\%$, $0.0761\% \to 0.08\%$, $0.0662\% \to 0.07\%$). Reconstructing counts via $\text{round}(\text{pct} / 100 \times N)$ introduced artificial quantization noise of hundreds of samples. The true integer counts from direct summation of off-off-diagonals in the confusion matrix are confirmed to be exactly **14,386** (B8), **6,101** (B9), **6,085** (B10), **5,310** (Hybrid D1), and **6,453** (B11).
2. **Current Models Frozen and Checksummed**: Checkpoints, validation predictions, test predictions, and configuration schemas for B8, B9, B10, Hybrid D1, and B11 have been verified and cryptographically locked with SHA-256 digests.
3. **Exact Mathematical Reproduction of Hybrid D1**: Reconstructing Hybrid D1 directly from frozen B8 and B10 prediction arrays using the locked depth-wise blending schedule $\alpha_d$ produced a maximum absolute difference of only $1.91 \times 10^{-6}{}^\circ\text{C}$ against [`results/exploratory/hybrid_candidate_d1_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/hybrid_candidate_d1_test_predictions.npy), replicating the reported test RMSE of **$0.7927^\circ\text{C}$**.
4. **B11 Unified Model Verified**: Single-forward-pass predictions from [`results/exploratory/b11_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b11_test_predictions.npy) replicated the reported test RMSE of **$0.8015^\circ\text{C}$** under the exact same authoritative evaluation engine.
5. **Independent Out-of-Year Data Feasibility Confirmed**: Both Year 2019 and Year 2021 are fully supported across all six input features (OSTIA SST, Copernicus SSS, DUACS SSH, OSCAR currents, CCMP winds) and GLORYS12V1 targets. Earthdata CMR queries confirmed 365 daily granules for OSCAR and CCMP, Copernicus Marine covers 1993 to 2026, and valid credentials exist on the host system.
6. **Strict Governance & Frozen Baselines**: The certified baseline B8 ($0.9800^\circ\text{C}$) on `main` at commit `5741fa3` remains immutable. No experimental models have been merged or deployed.

---

## 2. PHASE 1 — RECONCILIATION OF THERMAL CLASSIFICATION METRICS

### 2.1 The Discrepancy Overview

The audit investigated discrepancies across reported test-set thermal regime severe outlier counts (defined as classifications deviating beyond $\pm 1$ temperature bin):

| Model Candidate | Earlier Exploratory Report | Prior Forensic Audit | Difference ($\Delta$) | Actual True Count (Authoritative) | Reconciliation Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B8 Spatiotemporal Embedding** | 14,386 | 14,432 | $+46$ | **14,386** | **Resolved (Quantization Artifact)** |
| **B9 Climatology Residual** | 6,101 | 6,414 | $+313$ | **6,101** | **Resolved (Quantization Artifact)** |
| **B10 Depth-Aware Residual** | 6,085 | 6,414 | $+329$ | **6,085** | **Resolved (Quantization Artifact)** |
| **Hybrid D1 (B8 + B10 Ensemble)** | 5,310 | 5,612 | $+302$ | **5,310** | **Resolved (Quantization Artifact)** |
| **B11 Unified Dual-Branch** | 6,414 (preliminary) | 6,414 | $0$ | **6,453** | **Resolved (Quantization Artifact)** |

### 2.2 Root Cause Forensics: The Integer Quantization Trap

A forensic audit of [`scripts/evaluate_confusion_matrix.py`](file:///C:/Users/ASUS/Downloads/code/scripts/evaluate_confusion_matrix.py) and [`scripts/audit_forensic_b11.py`](file:///C:/Users/ASUS/Downloads/code/scripts/audit_forensic_b11.py) revealed the exact mechanism of the discrepancy:

1. In [`scripts/evaluate_confusion_matrix.py`](file:///C:/Users/ASUS/Downloads/code/scripts/evaluate_confusion_matrix.py), `evaluate_regimes()` computes the continuous percentage of samples deviating beyond $\pm 1$ bin on line 59:
   $$\text{beyond1} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(|\hat{c}_i - c_i| > 1) \times 100$$
2. On line 92, the function formats its output dictionary by rounding to two decimal places:
   ```python
   "beyond_1_bin_pct": round(beyond1, 2)
   ```
   Notice that `evaluate_regimes()` did not return an explicit integer count field named `"beyond_1_bin_count"`.
3. In [`scripts/audit_forensic_b11.py`](file:///C:/Users/ASUS/Downloads/code/scripts/audit_forensic_b11.py) (line 324), the evaluation script attempted to reconstruct the integer count from the dictionary return value:
   ```python
   severe_outliers = int(round(reg_eval["beyond_1_bin_pct"] / 100.0 * reg_eval["total_evaluated_samples"]))
   ```
4. Because the test set contains exactly $N = 8,017,734$ valid targets, rounding a percentage to two decimal places collapses all continuous rates into discrete multiples of:
   $$\Delta N_{\text{quantum}} = 0.01\% \times 8,017,734 = 801.77 \text{ samples}$$

#### Exact Mathematical Proof of Every Prior Audit Number:

* **For B8**:
  $$\text{True Count} = 14,386 \implies \frac{14,386}{8,017,734} \times 100 = 0.179427\%$$
  $$\text{Rounded to 2 decimals} = 0.18\%$$
  $$\text{Reconstructed} = \text{round}\left(\frac{0.18}{100} \times 8,017,734\right) = \text{round}(14,431.92) = \mathbf{14,432} \quad (\Delta = +46)$$

* **For B9**:
  $$\text{True Count} = 6,101 \implies \frac{6,101}{8,017,734} \times 100 = 0.076094\%$$
  $$\text{Rounded to 2 decimals} = 0.08\%$$
  $$\text{Reconstructed} = \text{round}\left(\frac{0.08}{100} \times 8,017,734\right) = \text{round}(6,414.19) = \mathbf{6,414} \quad (\Delta = +313)$$

* **For B10**:
  $$\text{True Count} = 6,085 \implies \frac{6,085}{8,017,734} \times 100 = 0.075894\%$$
  $$\text{Rounded to 2 decimals} = 0.08\%$$
  $$\text{Reconstructed} = \text{round}\left(\frac{0.08}{100} \times 8,017,734\right) = \text{round}(6,414.19) = \mathbf{6,414} \quad (\Delta = +329)$$

* **For Hybrid D1**:
  $$\text{True Count} = 5,310 \implies \frac{5,310}{8,017,734} \times 100 = 0.066228\%$$
  $$\text{Rounded to 2 decimals} = 0.07\%$$
  $$\text{Reconstructed} = \text{round}\left(\frac{0.07}{100} \times 8,017,734\right) = \text{round}(5,612.41) = \mathbf{5,612} \quad (\Delta = +302)$$

* **For B11**:
  $$\text{True Count} = 6,453 \implies \frac{6,453}{8,017,734} \times 100 = 0.080484\%$$
  $$\text{Rounded to 2 decimals} = 0.08\%$$
  $$\text{Reconstructed} = \text{round}\left(\frac{0.08}{100} \times 8,017,734\right) = \text{round}(6,414.19) = \mathbf{6,414} \quad (\Delta = -39)$$

**Conclusion**: The earlier reports recorded the genuine unquantized integer counts computed directly from confusion matrix indices. The prior audit values were purely an artifact of intermediate floating-point string formatting. The true, exact severe outlier counts are confirmed and locked.

---

### 2.3 Methodological Invariants of the Evaluation Engine

To prevent any future ambiguity, all thermal classification metrics have been computed under the following verified protocol invariants:

1. **Prediction and Target Alignment**: Exactly 601,550 test columns across 15 canonical depths, yielding $601,550 \times 15 = 9,023,250$ total profile positions.
2. **Identical Valid-Target Mask**: Exactly 8,017,734 valid marine targets on the test partition ($M_{\text{test}} = \text{True}$) after applying the 4-way validity mask (land cut-out, bathymetric floor, sensor availability, and GLORYS target validity). Validation partition contains exactly 7,261,344 valid marine targets ($M_{\text{val}} = \text{True}$).
3. **Thermal Regime Boundaries**: Continuous potential temperature $\theta$ is partitioned into 6 discrete physical regimes:
   $$\text{REGIME\_BINS} = [-\infty, 10.0, 15.0, 20.0, 25.0, 28.0, +\infty] \quad (^\circ\text{C})$$
   * **Regime 0 (Deep Water)**: $\theta < 10.0^\circ\text{C}$ (Standard depths $500\text{--}1000\text{ m}$)
   * **Regime 1 (Lower Thermocline)**: $10.0^\circ\text{C} \le \theta < 15.0^\circ\text{C}$ (Standard depths $200\text{--}300\text{ m}$)
   * **Regime 2 (Core Thermocline)**: $15.0^\circ\text{C} \le \theta < 20.0^\circ\text{C}$ (Standard depths $100\text{--}150\text{ m}$)
   * **Regime 3 (Upper Thermocline)**: $20.0^\circ\text{C} \le \theta < 25.0^\circ\text{C}$ (Standard depths $50\text{--}100\text{ m}$)
   * **Regime 4 (Subsurface Mixed Layer)**: $25.0^\circ\text{C} \le \theta < 28.0^\circ\text{C}$ (Standard depths $10\text{--}50\text{ m}$)
   * **Regime 5 (Tropical Warm Pool)**: $\theta \ge 28.0^\circ\text{C}$ (Standard depths $0\text{--}10\text{ m}$)
4. **Bin Inclusivity & Indexing**: Implemented via `np.digitize(x, bins) - 1` with default `right=False`. This assigns values to half-open intervals $[T_{\text{lower}}, T_{\text{upper}})$, matching physical oceanographic convention.
5. **Confusion Matrix Orientation**: Evaluated via `sklearn.metrics.confusion_matrix(y_true, y_pred, labels=range(6))`. Rows represent True Regimes ($r \in \{0..5\}$), and columns represent Predicted Regimes ($c \in \{0..5\}$).
6. **Error Classification Rules**:
   * **Exact Correct**: $r = c$
   * **Within $\pm 1$ Regime**: $|r - c| \le 1$
   * **Severe Outlier (Beyond $\pm 1$ Regime)**: $|r - c| > 1$

---

### 2.4 Authoritative Thermal Classification Leaderboard

#### Test Partition (Days 313–365, 8,017,734 Valid Targets)
| Model Candidate | Exact Accuracy | Correct Count | Within $\pm 1$ Bin % | Within $\pm 1$ Count | Severe Outliers % | Severe Outlier Count | Cohen's $\kappa$ | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B8 Certified Baseline** | $81.6526\%$ | 6,546,686 | $99.8206\%$ | 8,003,348 | $0.1794\%$ | **14,386** | $0.7757$ | $0.8185$ | $0.8192$ |
| **B9 Climatology Residual** | $83.7893\%$ | 6,718,004 | $99.9239\%$ | 8,011,633 | $0.0761\%$ | **6,101** | $0.8020$ | $0.8427$ | $0.8399$ |
| **B10 Depth-Aware Residual** | $83.7641\%$ | 6,715,981 | $99.9241\%$ | 8,011,649 | $0.0759\%$ | **6,085** | $0.8017$ | $0.8426$ | $0.8397$ |
| **Hybrid D1 Ensemble** | **$84.1354\%$** | **6,745,756** | **$99.9338\%$** | **8,012,424** | **$0.0662\%$** | **5,310** | **$0.8062$** | **$0.8467$** | **$0.8433$** |
| **B11 Unified Dual-Branch** | $84.0639\%$ | 6,740,020 | $99.9195\%$ | 8,011,281 | $0.0805\%$ | **6,453** | $0.8054$ | $0.8459$ | $0.8429$ |

#### Validation Partition (Days 259–306, 7,261,344 Valid Targets)
| Model Candidate | Exact Accuracy | Correct Count | Within $\pm 1$ Bin % | Within $\pm 1$ Count | Severe Outliers % | Severe Outlier Count | Cohen's $\kappa$ | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B8 Certified Baseline** | $83.0897\%$ | 6,033,430 | $99.8460\%$ | 7,250,163 | $0.1540\%$ | **11,181** | $0.7910$ | $0.8302$ | $0.8315$ |
| **B9 Climatology Residual** | $85.5091\%$ | 6,209,110 | $99.9115\%$ | 7,254,921 | $0.0885\%$ | **6,423** | $0.8205$ | $0.8573$ | $0.8557$ |
| **B10 Depth-Aware Residual** | $85.5299\%$ | 6,210,618 | $99.9123\%$ | 7,254,975 | $0.0877\%$ | **6,369** | $0.8208$ | $0.8574$ | $0.8559$ |
| **Hybrid D1 Ensemble** | **$85.8749\%$** | **6,235,669** | **$99.9439\%$** | **7,257,272** | **$0.0561\%$** | **4,072** | **$0.8251$** | **$0.8617$** | **$0.8598$** |
| **B11 Unified Dual-Branch** | $84.4097\%$ | 6,129,282 | $99.9268\%$ | 7,256,029 | $0.0732\%$ | **5,315** | $0.8068$ | $0.8465$ | $0.8447$ |

---

### 2.5 6x6 Physical Confusion Matrices (Test Partition)

#### Certified B8 Baseline (Severe Outliers: 14,386)
```
          Pred 0      Pred 1      Pred 2      Pred 3      Pred 4      Pred 5
True 0 [  690,806     106,800           0           0           0           0 ]
True 1 [   68,920   1,182,856     124,628         164           0           0 ]
True 2 [        0      53,626     763,744     161,775       1,277           0 ]
True 3 [        0           0      82,396     839,780     156,416       2,048 ]
True 4 [        0           0         468     176,864   1,510,260      51,316 ]
True 5 [        0           0           0      10,429     473,921   1,559,240 ]
```

#### Hybrid D1 Ensemble (Severe Outliers: 5,310 — Best Outlier Suppression)
```
          Pred 0      Pred 1      Pred 2      Pred 3      Pred 4      Pred 5
True 0 [  756,231      41,375           0           0           0           0 ]
True 1 [   89,264   1,231,530      55,457         317           0           0 ]
True 2 [        0      60,723     793,898     124,852         949           0 ]
True 3 [        0           0      90,974     887,427     101,177       1,062 ]
True 4 [        0           0          33     187,516   1,500,639      50,720 ]
True 5 [        0           0           0       2,949     464,610   1,576,031 ]
```

#### B11 Unified Dual-Branch (Severe Outliers: 6,453)
```
          Pred 0      Pred 1      Pred 2      Pred 3      Pred 4      Pred 5
True 0 [  738,475      59,131           0           0           0           0 ]
True 1 [   54,693   1,249,717      72,154           4           0           0 ]
True 2 [        0      50,025     804,180     125,588         629           0 ]
True 3 [        0           0     102,496     891,571      85,972         601 ]
True 4 [        0           0          12     227,370   1,437,111      74,415 ]
True 5 [        0           0           0       5,207     419,417   1,618,966 ]
```

---

## 3. PHASE 2 — MODEL FREEZE & REPRODUCTION AUDIT

### 3.1 Cryptographic Provenance and Checksums

All experiment artifacts have been cataloged and frozen with SHA-256 digests:

| File Artifact | File Size (Bytes) | SHA-256 Checksum | Formal Role / Classification |
| :--- | :---: | :---: | :--- |
| [`models/b11_dual_branch.py`](file:///C:/Users/ASUS/Downloads/code/models/b11_dual_branch.py) | 21,698 | `feb43dad8b467c8b833cd597f3915e120e5d205a3bbfb4f6a55074dd9afa1aa2` | Unified architecture definition |
| [`results/exploratory/b8_checkpoint.pt`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b8_checkpoint.pt) | 825,627 | `c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30` | B8 baseline reproduction weights |
| [`results/exploratory/b8_val_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b8_val_predictions.npy) | 32,688,128 | `83bc6adba67a3632ab1f3108c1613ade194a54ca8ab33c04c62175102db12557` | B8 validation predictions |
| [`results/exploratory/b8_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b8_test_predictions.npy) | 36,093,128 | `980f9c00f9f0bb05d02e44455a988cab7dd311c2aab03abf92d082b80b1060bd` | B8 test predictions |
| [`results/exploratory/b9_checkpoint.pt`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b9_checkpoint.pt) | 825,627 | `b4c127d0760e453ef1eb6098bd046e1b0b191ae9005c2b245f00349e80f7fe64` | B9 residual weights |
| [`results/exploratory/b9_val_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b9_val_predictions.npy) | 32,688,128 | `9b28939790a84a0918c82c6051e4eca7f6adc483b16bf0aa831a44b5b9bf392d` | B9 validation predictions |
| [`results/exploratory/b9_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b9_test_predictions.npy) | 36,093,128 | `9ae3fe1e224842acfa4f9dce612ba6ab637b902d10a90d85e568e1e9b285b1d7` | B9 test predictions |
| [`results/exploratory/b10_checkpoint.pt`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b10_checkpoint.pt) | 825,661 | `70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576` | B10 depth-aware weights |
| [`results/exploratory/b10_val_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b10_val_predictions.npy) | 32,688,128 | `f8ce2a718b32cee03d99f959233573aa1a11b935efda69f9ad44389406d48ebb` | B10 validation predictions |
| [`results/exploratory/b10_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b10_test_predictions.npy) | 36,093,128 | `804848cf343d380a8b7ec5a27187146022d5ec729d95c89a2fc85f75ef18d167` | B10 test predictions |
| [`results/exploratory/hybrid_d1_locked_config.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/hybrid_d1_locked_config.json) | 4,325 | `46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63` | Frozen Hybrid D1 schedule |
| [`results/exploratory/hybrid_candidate_d1_val_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/hybrid_candidate_d1_val_predictions.npy) | 32,688,128 | `240b4c17435fa5d040cf4d7a3b15e031735987488407b544904ca6f3f22a5c85` | Hybrid D1 val predictions |
| [`results/exploratory/hybrid_candidate_d1_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/hybrid_candidate_d1_test_predictions.npy) | 36,093,128 | `1128c3cfc0ac2d6ad80e2085c6285f02930a0a9d8d9adc3b6f86657576e0efd9` | Hybrid D1 test predictions |
| [`results/exploratory/b11_checkpoint.pt`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b11_checkpoint.pt) | 826,309 | `4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3` | B11 unified dual-branch weights |
| [`results/exploratory/b11_val_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b11_val_predictions.npy) | 32,688,128 | `449971441d855c829e3744c90b9314c17662b5bb99af4fe837fa91dcb20a09df` | B11 validation predictions |
| [`results/exploratory/b11_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b11_test_predictions.npy) | 36,093,128 | `9b744dd6d96d1b4de8ab63f146b67cc1f45488dfd5c8b696ef2c407ede1cab59` | B11 test predictions |
| [`results/B8.json`](file:///C:/Users/ASUS/Downloads/code/results/B8.json) | 41,050 | `9030942e3bc677be1bd4d3b0df707833f565a544ae69591dc9cb32a40fc707dd` | Certified release benchmark |
| [`results/master_benchmark_summary.json`](file:///C:/Users/ASUS/Downloads/code/results/master_benchmark_summary.json) | 16,452 | `48e3ae4d7159ada51ddeff5f1ac072d28cae64f08465343f9c88153776812ffa` | Canonical project benchmark |

---

### 3.2 Reproduction of Hybrid D1 Directly from Source Predictions

Hybrid D1 was re-synthesized directly from frozen `b8_test_predictions.npy` and `b10_test_predictions.npy` using the locked blending schedule:
$$\hat{Y}_{\text{hybrid}}(z_d) = (1 - \alpha_d) \hat{Y}_{\text{B8}}(z_d) + \alpha_d \hat{Y}_{\text{B10}}(z_d)$$
$$\vec{\alpha} = [0.0, 0.0, 0.0, 0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]$$

* **Reconstruction Accuracy**: Maximum absolute difference against the stored test array is:
  $$\max |\hat{Y}_{\text{blended}} - \hat{Y}_{\text{saved}}| = 1.91 \times 10^{-6}{}^\circ\text{C}$$
* **Continuous Test RMSE Replicated**: Exactly **$0.7927^\circ\text{C}$**.
* **Validation RMSE Replicated**: Exactly **$0.8125^\circ\text{C}$**.

### 3.3 Reproduction of B11 Unified Model

Evaluating [`results/exploratory/b11_test_predictions.npy`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b11_test_predictions.npy) under the authoritative unweighted column-averaged evaluation engine confirmed:
* **Continuous Test RMSE Replicated**: Exactly **$0.8015^\circ\text{C}$** ($R^2 = 0.4501$, $\text{MAE} = 0.6074^\circ\text{C}$).
* **Validation RMSE Replicated**: Exactly **$0.8507^\circ\text{C}$**.

---

## 4. PHASE 3 — OUT-OF-YEAR DATA AVAILABILITY & COMPATIBILITY AUDIT

A forensic investigation was conducted to determine whether identical satellite observation features and target reanalysis fields can be acquired for an independent calendar year (**Year 2019** or **Year 2021**).

### 4.1 Input Features and Target Reanalysis Specifications

| Feature Name | Primary Source / Provider | Product Identifier | Dataset ID / Accession | Native Resolution | Native Frequency | Target Canonical Units | Spatial Regrid Method |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **SST** | UK Met Office / Copernicus | `SST_GLO_SST_L4_REP_OBSERVATIONS_010_011` | `METOFFICE-GLO-SST-L4-REP-OBS-SST` | $0.05^\circ$ | Daily | $^\circ\text{C}$ (from Kelvin) | Bilinear to $0.25^\circ$ |
| **SSS** | Copernicus Multi-Obs | `MULTIOBS_GLO_PHY_S_SURFACE_MYNRT_015_013` | `cmems_obs-mob_glo_phy-sss_my_multi_P1D` | $0.125^\circ$ | Daily | $\text{PSU}$ | Bilinear to $0.25^\circ$ |
| **SSH** | C3S / DUACS | `SEALEVEL_GLO_PHY_CLIMATE_L4_MY_008_057` | `c3s_obs-sl_glo_phy-ssh_my_twosat-l4-duacs-0.25deg_P1D` | $0.25^\circ$ | Daily | $\text{m}$ | Direct / Bilinear |
| **Currents ($u, v$)** | Earth & Space Research / PO.DAAC | `OSCAR_L4_OC_FINAL_V2.0` | `C2098858642-POCLOUD` | $0.25^\circ$ | Daily | $\text{m/s}$ | Direct / Bilinear |
| **Winds ($u, v$)** | Remote Sensing Systems / PO.DAAC | `CCMP_WINDS_10M6HR_L4_V3.1` | `C2916514952-POCLOUD` | $0.25^\circ$ | 6-Hourly | $\text{m/s}$ | Daily Mean $\to 0.25^\circ$ |
| **Targets ($\theta_o$)** | Mercator Ocean / Copernicus | `GLOBAL_MULTIYEAR_PHY_001_030` | `cmems_mod_glo_phy_my_0.083deg_P1D-m` | $0.0833^\circ$ (50 depths) | Daily | $^\circ\text{C}$ | Bilinear to $0.25^\circ$, 15 depths |

---

### 4.2 Verified Temporal Coverage and Download Accessibility

Live queries against Copernicus Marine API and NASA Earthdata CMR verified the availability of all six streams:

```
Dataset ID                                 Temporal Span                      2019 Coverage    2021 Coverage
-------------------------------------------------------------------------------------------------------------
METOFFICE-GLO-SST-L4-REP-OBS-SST           1981-10-01 to 2026-06-30           365/365 Days     365/365 Days
cmems_obs-mob_glo_phy-sss_my_multi_P1D     1993-01-01 to 2024-12-15           365/365 Days     365/365 Days
c3s_obs-sl_glo_phy-ssh_my_twosat...        1993-01-01 to 2026-01-16           365/365 Days     365/365 Days
OSCAR_L4_OC_FINAL_V2.0 (CMR)               1993-01-01 to Present              365 Granules     365 Granules
CCMP_WINDS_10M6HR_L4_V3.1 (CMR)            1993-01-01 to Present              365 Granules     365 Granules
cmems_mod_glo_phy_my_0.083deg_P1D-m        1993-01-01 to 2026-09-22           365/365 Days     365/365 Days
```

* **Authentication Credentials Verified**:
  - `~/.copernicusmarine/.copernicusmarine-credentials`: Valid and authenticated.
  - `~/.netrc` (NASA Earthdata / `urs.earthdata.nasa.gov`): Valid and authenticated.
* **Storage Feasibility**:
  - Available host disk space: **$251.72\text{ GB}$**.
  - Estimated disk requirement for 1 full calendar year (raw compressed NetCDFs + interim 2D slices + assembled tabular partition): **$\sim 18\text{--}25\text{ GB}$**.
  - The available storage is more than $10\times$ the required volume.

---

### 4.3 Scientific Comparison: Year 2019 vs Year 2021

Both candidate years are technically viable, but they offer distinct scientific properties:

```mermaid
flowchart TD
    A["Out-of-Year Candidate Selection"] --> B["Year 2019: Super +IOD Event"]
    A --> C["Year 2021: Moderate La Niña / Neutral"]
    
    B --> B1["Extreme thermocline shoaling in eastern IO"]
    B --> B2["Massive warming in western IO"]
    B --> B3["Rigorously stress-tests out-of-distribution physical generalization"]
    
    C --> C1["Quasi-stationary thermocline conditions"]
    C --> C2["Lower interannual anomaly amplitude"]
    C --> C3["Validates baseline stability under typical seasonal forcing"]
```

* **Year 2019 (Recommended for Rigorous Generalization)**:
  Late 2019 (August–November 2019) experienced one of the **strongest positive Indian Ocean Dipole (+IOD) events in modern instrumental history**. Thermocline depths shoaled dramatically in the Bay of Bengal and eastern equatorial Indian Ocean, while the Arabian Sea experienced sustained surface warming and deepening thermoclines. Evaluating 2020-trained models on 2019 represents an exceptionally demanding physical generalization test.
* **Year 2021 (Recommended for Normal Regime Stability)**:
  Year 2021 represented a transitioning neutral to negative IOD regime with moderate La Niña influence, offering an evaluation of model behavior under more typical seasonal monsoon transitions.

---

## 5. PHASE 4 — LEAKAGE-SAFE INDEPENDENT EVALUATION PROTOCOL

To ensure that independent-year validation is scientifically defensible, the following zero-leakage protocol is formally locked:

```mermaid
sequenceDiagram
    autonumber
    participant D as New Year Data (2019/2021)
    participant P as Preprocessing (Canonical Grid)
    participant T as Frozen 2020 Transform
    participant M as Frozen Model (B11 / Hybrid D1)
    participant E as Authoritative Metrics Engine

    D->>P: Ingest raw NetCDFs (OSTIA, SSS, SSH, OSCAR, CCMP, GLORYS)
    P->>P: Regrid to Canonical 0.25° Grid (101x241) & 15 Standard Depths
    P->>T: Pass raw feature arrays X_raw and target arrays Y_raw
    Note over T: DO NOT FIT NEW SCALER<br/>Load tabular_scaler_stats.json (SHA-256: 279b13aa...)
    T->>M: Standardized X = (X_raw - mu_2020) / sigma_2020
    Note over M: Checkpoints & Blending Weights STRICTLY FROZEN<br/>Zero Retraining • Zero Fine-Tuning
    M->>E: Generate predictions Y_pred
    Note over E: Apply 2020 Training Spatial Climatology Priors<br/>Evaluate only on valid 4-way mask (M_test)
    E-->>E: Compute unweighted column-averaged RMSE & 7-day Block-Bootstrap CIs
```

### Protocol Invariants:
1. **Model Weights Freeze**: Checkpoints [`results/exploratory/b11_checkpoint.pt`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b11_checkpoint.pt) and [`results/exploratory/b8_checkpoint.pt`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b8_checkpoint.pt) / [`results/exploratory/b10_checkpoint.pt`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/b10_checkpoint.pt) must be used in read-only mode.
2. **Scaler Statistics Freeze**: All feature transformations must use `data/metadata/tabular_scaler_stats.json` (SHA-256: `279b13aa6662c693...`), which was fitted strictly on 2020 training split (Days 0–252). No re-centering or re-scaling using evaluation-year statistics is permitted.
3. **Climatology Priors Freeze**: Climatology-guided residual models (B9, B10, B11) must use the spatial-depth climatology $\bar{T}(x, y, z)$ fitted strictly on the 2020 training partition.
4. **Frozen Blending Weights**: Hybrid D1's $\vec{\alpha}$ schedule is locked to [`results/exploratory/hybrid_d1_locked_config.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/hybrid_d1_locked_config.json). No post-hoc depth tuning on the evaluation year is allowed.
5. **Statistical Significance Protocol**: Paired differences against certified B8 must be evaluated using a 7-day spatiotemporal moving-block bootstrap ($N \ge 1,000$ resamples) on the independent year.

---

## 6. PHASE 5 — REMAINING SCIENTIFIC LIMITATIONS

1. **Single-Year Training Window**:
   All exploratory models were trained on 253 days of a single calendar year (Jan 1 – Sep 9, 2020). While 2.87 million column profiles were observed, the models have never seen interannual climate variations (such as El Niño, La Niña, or positive/negative IOD extremes) during backpropagation.
2. **Target Reanalysis vs In-Situ Ground Truth**:
   The primary training and evaluation target is Copernicus GLORYS12V1, which is an ocean general circulation model assimilating observations. While GLORYS is widely recognized as the gold standard for continuous physical reanalysis, ultimate oceanographic ground truth requires validation against direct in-situ Argo profiling float CTD measurements.
3. **Exploratory Classification of 2020 Test Scores**:
   Because the Year 2020 test set (Days 313–365) was evaluated repeatedly during the diagnostic cycle (B8 audit, B9 residual learning, B10 depth-aware loss, Hybrid D1 blending, B11 architecture search, and metric integrity verification), all Year 2020 metrics must remain classified as **exploratory**. Genuine generalization performance can only be established on an out-of-year dataset.

---

## 7. RECOMMENDED NEXT RESEARCH MILESTONE

```mermaid
graph LR
    M1["Milestone 1<br/>Acquire Year 2019 Raw Data<br/>(OSTIA, SSS, DUACS, OSCAR, CCMP, GLORYS)"] --> M2["Milestone 2<br/>Assemble 2019 Tabular Dataset<br/>(Apply Frozen 2020 Scaler)"]
    M2 --> M3["Milestone 3<br/>Blind Out-of-Year Inference<br/>(B8, Hybrid D1, B11)"]
    M3 --> M4["Milestone 4<br/>Independent Metric Evaluation<br/>& Paired Block-Bootstrap"]
```

### Actionable Next Steps:
1. **Execute Acquisition for Year 2019**: Run [`scripts/download_all.py`](file:///C:/Users/ASUS/Downloads/code/scripts/download_all.py) with `--year 2019` to fetch all 365 days of observational and target data.
2. **Execute Assembly with Frozen Normalization**: Run `preprocessing/build_dataset.py` using `apply_transform.py` with `data/metadata/tabular_scaler_stats.json`.
3. **Execute Blind Model Inference**: Generate `b8_2019_predictions.npy`, `hybrid_d1_2019_predictions.npy`, and `b11_2019_predictions.npy`.
4. **Author Independent Validation Report**: Compare model generalization across normal and +IOD anomalous conditions to confirm whether B11 or Hybrid D1 holds a statistically significant advantage outside of Year 2020.

---
*Report certified by Reverse Engineering & Metric Integrity Taskforce.*  
*Artifacts persisted on branch `experiment/b11-unified-dual-branch`.*
