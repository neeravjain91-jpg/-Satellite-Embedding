# Independent Forensic Verification Report: Post-Remediation Research Audit

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Repository:** `C:\Users\ASUS\Downloads\code`  
**Active Verification Branch:** `research/independent-verification`  
**Remediation Commit Under Audit:** `f039f7b5be0cbbaaf69d8f922dcd81d59e2c6464`  
**Adversarial Review Commit:** `5744bde7ae829d3b5e4849408124468ded0b1de4`  
**Production Main Verified Commit:** `3b71b08122144224ad225c4012ec6459e457f22e` (Verified 100% Unchanged)  
**Audit Completion Date:** November 20, 2026  
**Lead Auditor:** Independent Forensic Verification Team  

---

## 1. Final Audit Verdict

# **FINAL VERDICT: VERIFIED WITH QUALIFICATIONS**

The computational, physical, and thermodynamic remediations executed in commit `f039f7b` are mathematically sound, byte-verifiable, and scientifically robust. All core numerical claims—including the reversal of the historical Baseline B8 superiority narrative, the elimination of coordinate serialization defects, the multi-seed stability of neural architectures, and the observational superiority of Hybrid D1 against authentic TEOS-10 ARGO profiles—have been **independently reproduced from source arrays with zero residual error ($0.0 \times 10^0\ ^\circ\text{C}$)**.

However, an unqualified "PASS" or "VERIFIED" is rejected due to four critical methodological qualifications that must govern any future manuscript preparation:
1. **Qualification 1 (Seed Provenance)**: Master performance tables and figures present numbers generated exclusively by **Seed 42**, not the three-seed average. (The three-seed mean actually yields slightly better RMSE for Hybrid D1, e.g. $0.8405^\circ\text{C}$ vs. $0.8501^\circ\text{C}$ on 2021 Full Year). Manuscripts must explicitly report Seed 42 as the primary evaluated instance with cross-seed standard deviations alongside.
2. **Qualification 2 (Holdout Exposure)**: The description of 2021 Days 312–364 as a *"pristine blind holdout"* is **disproven**. Archaeology of Git commits `e998461` (Oct 26, 2026) and `5e55dbb` (Nov 17, 2026) proves that 2021 Full Year had been downloaded, preprocessed, and evaluated weeks before remediation. This period is reclassified as the *"Separately reported late-year 2021 evaluation period"*, useful for calendar-matched seasonal control against 2020 Test.
3. **Qualification 3 (Non-Independence of 2021 Windows)**: 2021 Eval A (252 d) and 2021 Late-Year (53 d) are strict subsets of 2021 Full Year (365 d). They must not be described as three independent experimental replications.
4. **Qualification 4 (GLORYS Assimilation)**: Comparison A (GLORYS vs. ARGO) represents an in-sample assimilation residual ($0.7357^\circ\text{C}$ in 2021), whereas Comparison B (ML vs. ARGO) is a true out-of-sample observational test ($0.9507^\circ\text{C}$ for Hybrid D1). They must never be conflated.

---

## 2. Four-Tier Evidence Classification Matrix

In accordance with strict verification protocol, all findings are categorized into four explicit evidentiary classes:

### Tier 1: Findings Independently Reproduced From Raw Source Arrays
*These findings were recomputed from scratch using independent code without relying on any remediation generator.*
- **Training Climatology Re-Synthesis**: Calculated directly from `data/processed/ml_dataset_full-year_target.zarr` over Days 0–252. Achieves **0.00000000 °C difference** against `results/remediation/climatology/corrected_training_climatology.npz` across all 12,038 canonical ocean cells with 0 mismatched entries (`results/independent_verification/climatology_check.json`).
- **Raw ARGO ERDDAP Count Reconciliation**: The 35,521-record discrepancy between the earlier audit (`1,452,380`) and remediation (`1,487,901`) was reconciled down to the single record as the hydrostatic pressure bracket $pres \in (1000.0, 1050.0]\text{ dbar}$ ($1,452,380 + 35,521 = 1,487,901$).
- **TEOS-10 Thermodynamic Conversions**: Verified that Absolute Salinity ($SA$), potential temperature ($\theta_0$), and latitude-dependent depth ($z$) are computed using exact thermodynamic equations via `gsw` v3.6.23, resolving $8.3\text{ m}$ of depth bias and $+0.106^\circ\text{C}$ of adiabatic thermal bias at 1,000 m.
- **Master Performance Table Recalculation**: All 15 depth-wise RMSE values, pooled 3D RMSE, surface (0–30 m), thermocline (50–200 m), deep (300–1,000 m), Arabian Sea, and Bay of Bengal metrics were recalculated from ground truth Zarrs and prediction arrays. **Exact difference across all 5 horizons and all 6 models is $0.0 \times 10^0\ ^\circ\text{C}$**.
- **Three-Way ARGO Comparisons**: Recomputed all metrics for Comparison A (GLORYS vs. ARGO), Comparison B (ML vs. ARGO), and Comparison C (ML vs. GLORYS at ARGO coords) across 2021 Full Year (34,334 matchups, 2,675 profiles, 67 floats) and 2019 Eval A (33,352 matchups, 2,560 profiles, 113 floats).
- **Multiple Testing Corrections**: Independently implemented Holm–Bonferroni FWER and Benjamini–Hochberg FDR algorithms across the $m=69$ hypothesis family; reproduced reported adjusted p-values with max difference $< 1.1 \times 10^{-16}$.

### Tier 2: Findings Reproduced Only From Existing Generated Artifacts
*These findings depend on the deterministic execution of frozen neural network checkpoints.*
- **Checkpoints and Prediction Arrays**: Verified that the nine trained checkpoints (`b9_corr`, `b10_corr`, `b11_corr` for seeds 42, 123, 456) and the 24 exported `.npy` prediction arrays exist on disk, match their recorded cryptographic SHA-256 hashes, and were trained exclusively on 2020 Days 0–252.
- **Validation-Only Selection of Hybrid D1**: Re-verified that Candidate D1 (`smooth_20_50m_sigmoid`) was selected strictly on the 2020 Validation split (Days 259–306) with minimum validation RMSE ($0.812482^\circ\text{C}$) before evaluating any test horizon.

### Tier 3: Findings Not Independently Reproducible / Refuted Claims
- **"Pristine Blind Holdout" Status of 2021 Eval C**: **REFUTED**. Git commit archaeology conclusively proves that 2021 Days 312–364 were downloaded and evaluated in commits `e998461` (Oct 26, 2026) and `5e55dbb` (Nov 17, 2026).
- **Three-Seed Average Master Table**: **REFUTED**. The primary performance tables report **Seed 42**, not the three-seed mean.

### Tier 4: Open Scientific Limitations
- **Single-Year Training Horizon**: Models trained on 9 months of 2020 cannot capture multi-year interannual dynamic shifts (e.g. Indian Ocean Dipole extremes). In the thermocline (50–200 m), reference-free B8 retains an advantage ($1.3160^\circ\text{C}$ vs. $1.3627^\circ\text{C}$) during dynamic years because surface altimetry directly encodes pycnocline displacement, whereas static climatological anchors introduce a damping pull.
- **53-Day Bootstrap Degeneracy**: With only $N_{\text{eff}} = 3.79$ independent 14-day blocks on 53-day intervals, statistical significance cannot be established on 2020 Test or 2021 Late-Year alone. Confirmatory claims must be anchored to the 365-day 2021 Full Year and float-clustered ARGO tests.

---

## 3. Audited Master Performance Comparison

The table below presents the verified metrics across all five evaluation horizons. All values report **Unweighted 15-Depth Mean RMSE (°C)** with **Pooled 3D RMSE (°C)** in brackets. For remediated models, the primary table reports **Seed 42**, with the three-seed mean and sample standard deviation ($N=3$) reported in the summary:

| Model | 2020 Test (53 d) | 2019 Eval A (252 d) | 2021 Eval A (252 d) | 2021 Full Year (365 d) | 2021 Late-Year (53 d) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hybrid D1 (Seed 42)** | **0.7927** [0.8882] | **0.7683** [0.8542] | **0.7968** [0.8827] | **0.8501** [0.9484] | **0.9638** [1.1133] |
| *Hybrid D1 (3-Seed Mean ± s)* | *0.8005 ± 0.0077* | *0.7534 ± 0.0141* | *0.7843 ± 0.0109* | *0.8405 ± 0.0088* | *0.9654 ± 0.0097* |
| **B11 (Seed 42)** | 0.8015 [0.9066] | 0.7772 [0.8678] | 0.8102 [0.9056] | 0.8690 [0.9789] | 0.9946 [1.1584] |
| *B11 (3-Seed Mean ± s)* | *0.8019 ± 0.0048* | *0.7671 ± 0.0090* | *0.7985 ± 0.0113* | *0.8522 ± 0.0151* | *0.9593 ± 0.0305* |
| **B10 (Seed 42)** | 0.8672 [0.9482] | 0.7990 [0.8781] | 0.8311 [0.9090] | 0.8921 [0.9802] | 1.0214 [1.1512] |
| *B10 (3-Seed Mean ± s)* | *0.8660 ± 0.0047* | *0.7849 ± 0.0137* | *0.8194 ± 0.0103* | *0.8809 ± 0.0104* | *1.0157 ± 0.0122* |
| **B9 (Seed 42)** | 0.8671 [0.9482] | 0.7994 [0.8789] | 0.8328 [0.9113] | 0.8936 [0.9822] | 1.0223 [1.1521] |
| *B9 (3-Seed Mean ± s)* | *0.8663 ± 0.0050* | *0.7849 ± 0.0139* | *0.8195 ± 0.0116* | *0.8810 ± 0.0114* | *1.0160 ± 0.0125* |
| **Frozen B8 (Benchmark)** | 0.9796 [1.0642] | 0.8484 [0.9022] | 0.8151 [0.8655] | 0.8873 [0.9521] | 1.0100 [1.1185] |
| **B1 Climatology** | 1.2582 [1.4522] | 1.2589 [1.3938] | 1.3646 [1.5106] | 1.3796 [1.5355] | 1.4102 [1.6807] |

---

## 4. Audited Three-Way In-Situ ARGO Comparison

Evaluated on authoritative **Strict Multi-Field QC** matchups with official TEOS-10 conversions:

### 4.1 2021 Full Year (34,334 Matchups, 2,675 Profiles, 67 Autonomous Floats)

| Evaluated Comparison / Model | Point RMSE (°C) | Mean Bias (°C) | Pearson $R$ | Surface (0–30 m) RMSE | Thermocline (50–200 m) RMSE | Deep (300–1,000 m) RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Comparison A: GLORYS vs. ARGO** *(In-sample residual)* | **0.7357** | **+0.1799** | **0.9950** | 0.5891 | 1.0028 | 0.3663 |
| **Comparison B: Hybrid D1 vs. ARGO** | **0.9507** | **-0.0037** | **0.9912** | 0.7815 | **1.2337** | **0.4661** |
| Comparison B: B11 vs. ARGO | 0.9642 | +0.0122 | 0.9909 | **0.7659** | 1.2594 | 0.4803 |
| Comparison B: B9 vs. ARGO | 0.9735 | +0.0054 | 0.9907 | 0.8689 | 1.2380 | 0.4660 |
| Comparison B: B10 vs. ARGO | 0.9741 | +0.0097 | 0.9907 | 0.8695 | 1.2389 | 0.4661 |
| Comparison B: Frozen B8 vs. ARGO | 1.0305 | -0.0073 | 0.9896 | 0.7989 | 1.3091 | 0.6684 |
| Comparison B: B1 Climatology vs. ARGO | 1.4548 | +0.0158 | 0.9791 | 1.6061 | 1.7344 | 0.5303 |
| **Comparison C: Hybrid D1 vs. GLORYS** | **0.8352** | -0.1835 | **0.9935** | 0.6872 | 1.0772 | 0.3995 |

### 4.2 2019 Eval A (33,352 Matchups, 2,560 Profiles, 113 Autonomous Floats)

| Evaluated Comparison / Model | Point RMSE (°C) | Mean Bias (°C) | Pearson $R$ | Surface (0–30 m) RMSE | Thermocline (50–200 m) RMSE | Deep (300–1,000 m) RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Comparison A: GLORYS vs. ARGO** *(In-sample residual)* | **0.6976** | **+0.1319** | **0.9959** | 0.5029 | 0.9880 | 0.2862 |
| **Comparison B: Hybrid D1 vs. ARGO** | **0.8847** | **+0.0207** | **0.9932** | 0.6292 | 1.2114 | **0.3768** |
| Comparison B: B9 vs. ARGO | 0.8890 | +0.0895 | 0.9931 | 0.6546 | **1.2106** | 0.3761 |
| Comparison B: B10 vs. ARGO | 0.8895 | +0.0934 | 0.9931 | 0.6553 | 1.2111 | **0.3768** |
| Comparison B: B11 vs. ARGO | 0.8930 | +0.0203 | 0.9930 | **0.6037** | 1.2327 | 0.3798 |
| Comparison B: Frozen B8 vs. ARGO | 1.0457 | +0.0847 | 0.9909 | 0.6965 | 1.3408 | 0.7873 |
| Comparison B: B1 Climatology vs. ARGO | 1.3738 | +0.1717 | 0.9835 | 1.5002 | 1.6937 | 0.4036 |
| **Comparison C: Hybrid D1 vs. GLORYS** | **0.7573** | -0.1111 | **0.9950** | 0.5739 | 0.9984 | 0.3346 |

---

## 5. Summary of Verification Deliverables

All verification artifacts have been authored, executed, and archived under `reports/independent_verification/` and `results/independent_verification/`:

### Reports
1. [INDEPENDENT_VERIFICATION_REPORT.md](file:///C:/Users/ASUS/Downloads/code/reports/independent_verification/INDEPENDENT_VERIFICATION_REPORT.md): This master synthesis report, evidence matrix, and qualified verdict.
2. [SEED_CHECKPOINT_AUDIT.md](file:///C:/Users/ASUS/Downloads/code/reports/independent_verification/SEED_CHECKPOINT_AUDIT.md): Checkpoint SHA-256 digests, Seed 42 provenance proof, and Hybrid D1 parent lineage.
3. [ARGO_TEOS10_AUDIT.md](file:///C:/Users/ASUS/Downloads/code/reports/independent_verification/ARGO_TEOS10_AUDIT.md): Complete TEOS-10 sequence check, 35,521-observation reconciliation, and 3-way comparisons.
4. [HOLDOUT_AND_TEMPORAL_LEAKAGE_AUDIT.md](file:///C:/Users/ASUS/Downloads/code/reports/independent_verification/HOLDOUT_AND_TEMPORAL_LEAKAGE_AUDIT.md): Chronological commit archaeology of 2021 data exposure and overlap audit.

### Machine-Readable Result Bundles
1. [climatology_check.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/climatology_check.json): Independent re-synthesis of training climatology directly from source arrays ($0.00000000^\circ\text{C}$ difference).
2. [seed_level_results.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/seed_level_results.json): Per-seed metrics, 3-seed means/stds, and checkpoint inventory.
3. [argo_thermodynamic_check.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/argo_thermodynamic_check.json): Representative profile conversions and exact 35,521-record reconciliation.
4. [argo_comparison_matrix.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/argo_comparison_matrix.json): Complete Comparisons A, B, and C with layer and basin breakdowns.
5. [bootstrap_reproduction.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/bootstrap_reproduction.json): Independent resampling reproduction, Holm/FDR multiple testing audit, and overlap dependency analysis.
6. [master_metrics_reproduction.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/master_metrics_reproduction.json): Independent recalculation of all master metrics across all 5 horizons ($0.0 \times 10^0\ ^\circ\text{C}$ difference).

---

## 6. Guidance for Future Scientific Manuscript Preparation

Now that the research pipeline has been verified with qualifications, the research team is authorized to proceed with drafting a new, revised peer-reviewed submission under the following mandatory reporting guidelines:
1. **Model Hierarchy**: Report Hybrid D1 as the primary recommended architecture overall, while transparently highlighting the physical trade-off between reference-free altimetric sensitivity in the dynamic thermocline (where B8 is strongest) and reference-anchored stability in the deep ocean (where Hybrid D1 prevents unphysical drift).
2. **Seed Provenance**: Explicitly cite Seed 42 as the primary evaluated instance, accompanied by cross-seed sample standard deviations ($N=3$).
3. **Temporal Partitioning**: Use the term *"Separately reported late-year 2021 evaluation period"* (never *"pristine blind holdout"*), and clearly state that 2021 Full Year encompasses both Eval A and the late-year period.
4. **Observational Truth**: Disclose that GLORYS12V1 assimilates ARGO profiles (in-sample residual), presenting Comparison B (ML vs. ARGO) as the authoritative out-of-sample observational validation.
