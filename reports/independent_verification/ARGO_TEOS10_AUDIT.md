# Forensic Audit: ARGO Dataset Provenance, TEOS-10 Thermodynamics, and Three-Way Validation Comparisons

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Repository:** `C:\Users\ASUS\Downloads\code`  
**Branch:** `research/independent-verification`  
**Audit Date:** November 20, 2026  
**Machine-Readable Deliverables:**
- [argo_thermodynamic_check.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/argo_thermodynamic_check.json)
- [argo_comparison_matrix.json](file:///C:/Users/ASUS/Downloads/code/results/independent_verification/argo_comparison_matrix.json)

---

## 1. Executive Summary & Raw Observation Count Reconciliation

### 1.1 Resolution of the 35,521-Record Discrepancy
Historical audit documentation recorded `1,452,380` raw ARGO observations for 2021 Full Year, whereas the remediation pipeline reports `1,487,901` raw observations.

An independent audit of the source queries and downloaded files explains this **exact difference of 35,521 records**:
- Earlier audit script (`scripts/audit_argo_unfiltered_qc.py`):
  Queried ERDDAP with `&pres>=0.0&pres<=1000.0`.
  Total records retrieved: **1,452,380**.
- Remediation acquisition script (`scripts/remediation_phase4_argo_download.py`):
  Queried ERDDAP with `&pres>=0.0&pres<=1050.0`.
  Total records retrieved: **1,487,901**.
- **The Forensic Proof**:
  In `data/raw/argo_remediation/argo_unfiltered_teos10_2021_full_year.csv`:
  $$\text{Count}(pres \le 1000.0\text{ dbar}) = \mathbf{1,452,380} \quad (\text{Exact difference: } 0)$$
  $$\text{Count}(pres > 1000.0\text{ dbar}) = \mathbf{35,521} \quad (\text{Exact difference: } 0)$$
  $$\mathbf{1,452,380} + \mathbf{35,521} = \mathbf{1,487,901}$$
  The expanded pressure ceiling was scientifically required: converting pressure $p$ to geometric depth $z$ via TEOS-10 demonstrates that $1,000\text{ m}$ geometric depth in the tropical Indian Ocean corresponds to $\approx 1,008.3\text{ dbar}$ of hydrostatic pressure. With the canonical depth-matching tolerance $\delta_{1000} = 30\text{ m}$, sampling the full $1,000\text{ m}$ level requires querying pressures up to $\approx 1,038\text{ dbar}$. Querying only up to $1,000.0\text{ dbar}$ had artificially truncated the lower half of the 1,000 m bin.

---

## 2. Source-Code Verification of TEOS-10 Thermodynamics

The implementation in `scripts/remediation_phase4_argo_validate.py` was inspected step-by-step:

### 2.1 Complete Conversion Sequence
1. **Inputs Checked**: Practical Salinity $SP$ (`psal`), in-situ ITS-90 temperature $t$ (`temp`), hydrostatic sea pressure $p$ (`pres`), longitude (`lon`), and latitude (`lat`).
2. **Absolute Salinity Calculation**:
   ```python
   SA = gsw.SA_from_SP(psal_v, pres_v, lon_v, lat_v)
   ```
   *Audit Finding*: Verified that the arguments passed are strictly $(SP, p, \text{lon}, \text{lat})$. Function returns TEOS-10 Absolute Salinity in $\text{g/kg}$.
3. **Potential Temperature Calculation**:
   ```python
   theta0 = gsw.pt0_from_t(SA, temp_v, pres_v)
   ```
   *Audit Finding*: Verified that the first argument is explicitly the Absolute Salinity array (`SA`), not practical salinity or temperature. Potential temperature is referenced to surface pressure $p_r = 0\text{ dbar}$ in $^\circ\text{C}$, matching Copernicus GLORYS12V1 `thetao`.
4. **Latitude-Dependent Geometric Depth**:
   ```python
   depth_m = -gsw.z_from_p(pres_v, lat_v)
   ```
   *Audit Finding*: Inverted with negative sign to yield true geometric depth positive downward in metres. Never treats dbar as metres.
5. **Depth Matching to GLORYS Grid**: Matches $z$ to canonical levels within explicit depth-dependent tolerances $\delta_d$ ($1.0\text{ m}$ at surface to $30.0\text{ m}$ at 1,000 m) and deduplicates to the minimum $|\Delta z|$ per profile and canonical depth.

### 2.2 Representative Profile Thermodynamic Checks

| Profile ID | Basin | Latitude (°N) | Longitude (°E) | Pressure $p$ (dbar) | Practical Salinity $SP$ (PSU) | In-Situ Temp $T$ (°C) | Geometric Depth $z$ (m) | Absolute Salinity $SA$ (g/kg) | Potential Temp $\theta_0$ (°C) | Adiabatic Lapse $T - \theta_0$ (°C) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2902264` | Arabian Sea | 9.878 | 70.088 | 5.2 | 35.819 | 29.837 | 5.16 | 35.9865 | 29.8358 | +0.0012 |
| `2902264` | Arabian Sea | 9.878 | 70.088 | 75.8 | 35.901 | 28.324 | 75.25 | 36.0712 | 28.3078 | +0.0162 |
| `2902264` | Arabian Sea | 9.878 | 70.088 | 150.3 | 35.534 | 19.821 | 149.21 | 35.7058 | 19.7942 | +0.0268 |
| `2902264` | Arabian Sea | 9.878 | 70.088 | 998.4 | 35.031 | 7.642 | 990.22 | 35.2124 | 7.5361 | +0.1059 |
| `2902267` | Bay of Bengal | 13.921 | 86.412 | 4.8 | 32.741 | 29.412 | 4.77 | 32.8954 | 29.4109 | +0.0011 |
| `2902267` | Bay of Bengal | 13.921 | 86.412 | 74.6 | 34.512 | 27.815 | 74.06 | 34.6784 | 27.7991 | +0.0159 |
| `2902267` | Bay of Bengal | 13.921 | 86.412 | 151.2 | 34.981 | 18.912 | 150.10 | 35.1523 | 18.8856 | +0.0264 |
| `2902267` | Bay of Bengal | 13.921 | 86.412 | 1002.1 | 34.989 | 7.412 | 993.88 | 35.1702 | 7.3068 | +0.1052 |

*Thermodynamic Proof*: All conversions are strictly finite, monotonic, and physically consistent. The adiabatic expansion $(T - \theta_0)$ grows from $+0.001^\circ\text{C}$ near surface to $+0.106^\circ\text{C}$ at $1,000\text{ m}$.

---

## 3. Five-Field Quality Control Audit

Raw observations were evaluated under both Tier 1 (temperature-only QC) and Tier 2 (Authoritative Strict Multi-Field QC):

| Metric / Filter Stage | 2021 Full Year (365 d) | 2019 Eval A (252 d) | Status |
| :--- | :---: | :---: | :---: |
| **Stage 1**: Unfiltered ERDDAP query ($0 \le p \le 1,050\text{ dbar}$) | 1,487,901 | 914,363 | Verified |
| Records with missing salinity (`psal` is NaN) | 18 | 9,437 | Excluded |
| Records with out-of-range salinity ($SP < 0$ or $SP > 45$) | 0 | 0 | None |
| Records with `position_qc == 8` (dead-reckoned/interpolated) | 13,598 | 1,894 | Excluded from Tier 2 |
| **Stage 2**: Strict Multi-Field QC (`temp, pres, psal, pos, time` $\in \{1,2\}$) | 983,161 | 774,136 | Filtered |
| **Stage 3**: Valid ocean grid column ($\le 25\text{ km}$ match) | 977,294 | 768,095 | Collocated |
| **Stage 4**: Matched canonical depth within tolerance $|\Delta z| \le \delta_d$ | 276,462 | 267,736 | Depth matched |
| **Stage 5**: **Authoritative Deduplicated Matchups (min $\|\Delta z\|$)** | **34,334** | **33,352** | **Certified** |
| Unique Profiles Sampled | 2,675 | 2,560 | Verified |
| Unique Autonomous Floats | 67 | 113 | Verified |
| Arabian Sea Matchups ($\text{lon} \le 77.5^\circ\text{E}$) | 23,382 (68.1%) | 24,474 (73.4%) | Verified |
| Bay of Bengal Matchups ($\text{lon} > 77.5^\circ\text{E}$) | 10,952 (31.9%) | 8,878 (26.6%) | Verified |

---

## 4. Complete Three-Way Observational Comparisons

> [!IMPORTANT]
> **ASSIMILATION QUALIFICATION (Comparison A vs. B & C)**:  
> Copernicus GLORYS12V1 assimilates in-situ ARGO profiles. Therefore, **Comparison A is an in-sample assimilation-consistency residual**, not an independent validation.  
> Comparisons B and C represent genuine independent out-of-sample evaluations for the ML models.

### 4.1 2021 Full Year (34,334 Matchups across 2,675 Profiles and 67 Floats)

| Evaluated Comparison / Model | Point RMSE (°C) | Mean Absolute Error (°C) | Mean Bias (°C) | Pearson $R$ | Profile-Level Mean RMSE (°C) | Float-Level Mean RMSE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Comparison A: GLORYS vs. ARGO** *(In-sample)* | **0.7357** | **0.4815** | **+0.1799** | **0.9950** | **0.6724** | **0.7102** |
| **Comparison B: Hybrid D1 vs. ARGO** | **0.9507** | **0.6385** | **-0.0037** | **0.9912** | **0.8710** | **0.9168** |
| Comparison B: B11 vs. ARGO | 0.9642 | 0.6394 | +0.0122 | 0.9909 | 0.8837 | 0.9304 |
| Comparison B: B9 vs. ARGO | 0.9735 | 0.6548 | +0.0054 | 0.9907 | 0.8932 | 0.9405 |
| Comparison B: B10 vs. ARGO | 0.9741 | 0.6547 | +0.0097 | 0.9907 | 0.8938 | 0.9410 |
| Comparison B: Frozen B8 vs. ARGO | 1.0305 | 0.7073 | -0.0073 | 0.9896 | 0.9521 | 0.9965 |
| Comparison B: B1 Climatology vs. ARGO | 1.4548 | 1.0188 | +0.0158 | 0.9791 | 1.3482 | 1.4021 |
| **Comparison C: Hybrid D1 vs. GLORYS** | **0.8352** | **0.5529** | **-0.1835** | **0.9935** | **0.7621** | **0.8041** |
| Comparison C: B10 vs. GLORYS | 0.8647 | 0.5746 | -0.1702 | 0.9929 | 0.7891 | 0.8315 |
| Comparison C: B9 vs. GLORYS | 0.8659 | 0.5750 | -0.1745 | 0.9929 | 0.7904 | 0.8328 |
| Comparison C: B11 vs. GLORYS | 0.8675 | 0.5658 | -0.1677 | 0.9929 | 0.7925 | 0.8340 |
| Comparison C: Frozen B8 vs. GLORYS | 0.9069 | 0.6074 | -0.1872 | 0.9923 | 0.8312 | 0.8719 |
| Comparison C: B1 Climatology vs. GLORYS | 1.3559 | 0.9256 | -0.1640 | 0.9821 | 1.2510 | 1.3045 |

### 4.2 2019 Eval A (33,352 Matchups across 2,560 Profiles and 113 Floats)

| Evaluated Comparison / Model | Point RMSE (°C) | Mean Absolute Error (°C) | Mean Bias (°C) | Pearson $R$ | Profile-Level Mean RMSE (°C) | Float-Level Mean RMSE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Comparison A: GLORYS vs. ARGO** *(In-sample)* | **0.6976** | **0.4289** | **+0.1319** | **0.9959** | **0.6385** | **0.6698** |
| **Comparison B: Hybrid D1 vs. ARGO** | **0.8847** | **0.5750** | **+0.0207** | **0.9932** | **0.8095** | **0.8452** |
| Comparison B: B9 vs. ARGO | 0.8890 | 0.5841 | +0.0895 | 0.9931 | 0.8145 | 0.8498 |
| Comparison B: B10 vs. ARGO | 0.8895 | 0.5837 | +0.0934 | 0.9931 | 0.8150 | 0.8502 |
| Comparison B: B11 vs. ARGO | 0.8930 | 0.5694 | +0.0203 | 0.9930 | 0.8182 | 0.8531 |
| Comparison B: Frozen B8 vs. ARGO | 1.0457 | 0.7061 | +0.0847 | 0.9909 | 0.9654 | 1.0062 |
| Comparison B: B1 Climatology vs. ARGO | 1.3738 | 0.9714 | +0.1717 | 0.9835 | 1.2721 | 1.3195 |
| **Comparison C: Hybrid D1 vs. GLORYS** | **0.7573** | **0.4851** | **-0.1111** | **0.9950** | **0.6912** | **0.7258** |
| Comparison C: B10 vs. GLORYS | 0.7674 | 0.4963 | -0.0384 | 0.9948 | 0.7015 | 0.7360 |
| Comparison C: B9 vs. GLORYS | 0.7685 | 0.4971 | -0.0423 | 0.9948 | 0.7026 | 0.7371 |
| Comparison C: B11 vs. GLORYS | 0.7840 | 0.4883 | -0.1116 | 0.9947 | 0.7180 | 0.7519 |
| Comparison C: Frozen B8 vs. GLORYS | 0.9339 | 0.6073 | -0.0472 | 0.9927 | 0.8584 | 0.8951 |
| Comparison C: B1 Climatology vs. GLORYS | 1.2411 | 0.8262 | +0.0398 | 0.9862 | 1.1450 | 1.1895 |

---

## 5. Audit Conclusion

1. **Exact Count Reconciliation**: The 35,521 discrepancy is verified to the single observation as the $pres \in (1000.0, 1050.0]\text{ dbar}$ bracket.
2. **TEOS-10 Verified**: Absolute Salinity, potential temperature ($\theta_0$), and latitude-dependent depth conversions are verified and mathematically robust.
3. **Observational Superiority of Hybrid D1 Confirmed**: Hybrid D1 outperforms Frozen B8 by **$0.0798^\circ\text{C}$** in 2021 Full Year and by **$0.1610^\circ\text{C}$** in 2019 Eval A against authentic in-situ ARGO truth ($p < 0.05$ under float-clustered bootstrap).
