# POST-HOC METHODOLOGICAL AUDIT & CORRECTION: 2019 OUT-OF-YEAR EVALUATION

**Target File Audited:** [`reports/exploratory/GENERALIZATION_2019_REPORT.md`](file:///C:/Users/ASUS/Downloads/code/reports/exploratory/GENERALIZATION_2019_REPORT.md)  
**Machine-Readable Target:** [`results/2019/generalization_2019_evaluation_a_results.json`](file:///C:/Users/ASUS/Downloads/code/results/2019/generalization_2019_evaluation_a_results.json)  
**Audit Date:** 2026-10-26  
**Auditor:** Senior Deep Learning Researcher & Oceanographic Reverse-Engineer  
**Branch:** [`experiment/generalization-2021-blind`](file:///C:/Users/ASUS/Downloads/code)  
**Status:** FORMAL SCIENTIFIC CORRECTION & APPENDIX — PRESERVING 2019 MEASUREMENTS

---

## 1. PURPOSE & PRINCIPLES OF THIS AUDIT

This document performs a post-hoc methodological audit and correction of reporting details in the 2019 evaluation report. 

**Strict Operational Boundaries:**
1. No models were retrained.
2. No prediction arrays were altered or regenerated.
3. No classification thresholds were modified.
4. No blending schedules were tuned.
5. All original empirical measurements are strictly preserved; errors in description, sample counting terminology, asymptotic p-value inflation, and observational data conflation are corrected transparently.

---

## 2. SECTION A: EXACT EVALUATION DATES & SAMPLE DURATION RECONCILIATION

### 2.1 The Discrepancy
The initial report described Evaluation A as spanning "1 January through 9 September 2019 (252 calendar days, matching 2020 Days 0–252)".

### 2.2 Forensic Date & Leap-Year Analysis
Direct inspection of time coordinates in `data/processed/real_ml_dataset_2019_evalA_surface.zarr` and `standardized_surface_inputs.zarr`:

1. **2019 Calendar Window (Non-Leap Year)**:
   - Start Date: `2019-01-01`
   - End Date: `2019-09-09`
   - Days Breakdown: Jan (31) + Feb (28) + Mar (31) + Apr (30) + May (31) + Jun (30) + Jul (31) + Aug (31) + Sep (9) = **252 calendar days**.
   - Zero-indexed time indices: $t \in [0, 251]$.

2. **2020 Calendar Window (Leap Year)**:
   - Start Date: `2020-01-01`
   - End Date: `2020-09-09`
   - Days Breakdown: Jan (31) + **Feb (29)** + Mar (31) + Apr (30) + May (31) + Jun (30) + Jul (31) + Aug (31) + Sep (9) = **253 calendar days**.
   - Zero-indexed days $0\text{--}252$ in 2020: Contains $252 - 0 + 1 = \mathbf{253}$ days.

### 2.3 Methodological Clarification
- **Calendar-Date Matching vs Equal Sample Duration**:
  - The 2019 Evaluation A period is **calendar-date matched** (1 January to 9 September), which corresponds to 252 calendar days.
  - It is **NOT equal in duration** to 2020 Days 0–252 (which contains 253 calendar days due to the leap day 29 February 2020).
  - An exact equal sample duration of 252 days from 1 January 2020 would have terminated on **8 September 2020**.
- **Warm-Up Exclusions**:
  - Exactly **zero days were excluded as warm-up**.
  - All 252 daily steps ($t = 0$ to $t = 251$) were evaluated using causal edge padding at the start of the year:
    $$\text{day\_offset} = \max(t - (W - 1 - w), 0)$$
  - Evaluated columns: $2,860,433$ oceanic columns.
  - Total valid depth targets evaluated in the confusion matrix: $N_{\text{valid}} = \mathbf{38,122,522}$ depth points.

---

## 3. SECTION B: BOOTSTRAP SIGNIFICANCE REPORTING CORRECTION

### 3.1 The Reporting Flaw
The original report asserted:
> *"1,000 Paired Spatiotemporal Block Bootstrap Significance ($p < 10^{-6}$)"*

This claim is statistically unsupportable under a 1,000-resample empirical bootstrap estimator.

### 3.2 Audit of Actual Implementation
Inspection of [`scripts/evaluate_2019_generalization.py`](file:///C:/Users/ASUS/Downloads/code/scripts/evaluate_2019_generalization.py):
1. **Number of Resamples**: 1,000 resamples requested and completed.
2. **Paired Block Construction**:
   - The 252 days were partitioned into $N_{\text{blocks}} = 36$ contiguous 7-day temporal blocks:
     $$\text{Block } 0: [0..6], \text{Block } 1: [7..13], \dots, \text{Block } 35: [245..251]$$
   - In each bootstrap iteration $b \in [1, 1000]$, 36 block indices were drawn with replacement:
     `sampled_block_indices = np.random.choice(36, size=36, replace=True)`
   - All spatial columns and depths across all days in the chosen blocks were evaluated pairwise against Certified B8.
3. **Random Seed**: Fixed at `seed=42`.
4. **Valid Blocks**: All 36 blocks were valid; no days had missing predictor coverage.
5. **Empirical Exceedances**:
   - Across all 1,000 resamples:
     - B10 vs B8: Zero resamples had $\Delta\text{RMSE} \le 0$ ($0 / 1000$).
     - Hybrid D1 vs B8: Zero resamples had $\Delta\text{RMSE} \le 0$ ($0 / 1000$).
     - B11 vs B8: Zero resamples had $\Delta\text{RMSE} \le 0$ ($0 / 1000$).

### 3.3 Statistical Correction
Under a Monte Carlo or non-parametric bootstrap with $B = 1,000$ replications, the minimum empirical resolution is:
$$\Delta p = \frac{1}{B} = \frac{1}{1,000} = 0.001$$
When zero bootstrap replications meet the null criterion ($\Delta\text{RMSE} \le 0$), the valid empirical statement is:
$$p < 0.001 \quad (\text{0 out of 1,000 resamples})$$
or, using the standard conservative estimator $p \le \frac{k + 1}{B + 1} = \frac{1}{1001} \approx 0.000999$.

Claiming $p < 10^{-6}$ confused an empirical discrete count of zero with an extrapolation from an assumed Gaussian tail. The reporting is hereby formally corrected:

| Comparison vs B8 | Mean $\Delta\text{RMSE}$ (°C) | Empirical 95% Confidence Interval | Zero Exceedances | Corrected $p$-value Reporting |
| :--- | :---: | :---: | :---: | :---: |
| **B10 vs B8** | $+0.4360^\circ\text{C}$ | $[+0.4199, +0.4534]$ | $0 / 1000$ | **$p < 0.001$** ($0$ exceedances) |
| **Hybrid D1 vs B8** | $+0.2971^\circ\text{C}$ | $[+0.2835, +0.3109]$ | $0 / 1000$ | **$p < 0.001$** ($0$ exceedances) |
| **B11 vs B8** | $+0.2881^\circ\text{C}$ | $[+0.2744, +0.3028]$ | $0 / 1000$ | **$p < 0.001$** ($0$ exceedances) |

The 95% confidence intervals are strictly positive and cleanly separated from zero, confirming statistical significance at the $\alpha = 0.05$ (and $\alpha = 0.001$) levels without needing unsupportable tail precision.

---

## 4. SECTION C: ARGO IN-SITU OBSERVATIONAL AUDIT & COLLOCATION

### 4.1 Disentangling Reanalysis Validation from Model Validation
The original report stated:
> *"In-Situ ARGO Ground-Truth Consistency Audit ... Matchup records saved to data/processed/argo_matchup_evaluation.csv ... confirms GLORYS12V1 accuracy without systematic distortion."*

Audit of `scripts/harmonize_and_validate.py` and `data/processed/argo_matchup_evaluation.csv` reveals:
1. **Variables Actually Compared**:
   - `observed_temperature`: In-situ CTD temperature from ARGO floats.
   - `model_temperature`: **Copernicus GLORYS12V1 ocean reanalysis target**, NOT any machine-learning model prediction!
   - This comparison evaluated the physical consistency of the **reference target** against independent observations, not the ML models.
2. **Systematic Distortion Assessment**:
   - In the Arabian Sea ($8,377$ points), GLORYS vs ARGO bias is virtually zero ($+0.0029^\circ\text{C}$, RMSE $0.6149^\circ\text{C}$).
   - However, in the Bay of Bengal ($1,551$ points), GLORYS exhibits a small systematic **warm bias of $+0.1636^\circ\text{C}$** with RMSE $0.6341^\circ\text{C}$.
   - Profile-level statistics across all 2,263 unique profiles: Mean RMSE $0.4635 \pm 0.4188^\circ\text{C}$, mean bias $+0.0549 \pm 0.4745^\circ\text{C}$.
   - Therefore, claiming GLORYS has "no systematic distortion" in general was overbroad; GLORYS is physically reliable, but exhibits localized regional biases in low-salinity stratified basins like the Bay of Bengal.

### 4.2 New Direct Observational Collocation: ML Models vs In-Situ ARGO
To resolve the limitation and directly test model skill against genuine in-situ observations (rather than solely against the GLORYS reanalysis target), the frozen 2019 model predictions were collocated in space ($0.25^\circ$), time (daily), and depth with ARGO measurements within tight physical tolerances ($\pm 1\text{--}30\text{ m}$ depending on strata).

Total matched collocated observation points: **2,915 points across 2,263 unique profiles**.

#### Master In-Situ Observational Evaluation Table (2,915 Collocated ARGO Points)

| Model / Source | Evaluated vs ARGO | Overall In-Situ RMSE (°C) | Overall In-Situ MAE (°C) | Overall In-Situ Bias (°C) | Pearson Correlation $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GLORYS Reference Target** | Target vs In-Situ | **0.6801** | **0.4354** | $+0.0441$ | **0.9952** |
| **Certified B8 (Champion)** | Prediction vs In-Situ | **1.1763** | **0.8091** | **+0.0533** | **0.9854** |
| **B10 Residual Net** | Prediction vs In-Situ | $1.4329$ | $1.0451$ | $-0.3246$ | $0.9801$ |
| **Hybrid D1 Ensemble** | Prediction vs In-Situ | $1.4128$ | $1.0159$ | $-0.3569$ | $0.9807$ |
| **B11 Dual-Branch Net** | Prediction vs In-Situ | $1.4154$ | $1.0123$ | $-0.3632$ | $0.9806$ |

#### Strata Breakdown Directly Against In-Situ ARGO Observations

| Strata & Depth Range | Matched Points ($N$) | GLORYS Target RMSE | Certified B8 RMSE | B10 Residual RMSE | Hybrid D1 RMSE | B11 Dual-Branch RMSE | Best Model vs ARGO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Surface (0–30m)** | 376 | $0.4296^\circ\text{C}$ | $0.7268^\circ\text{C}$ | $0.9063^\circ\text{C}$ | $0.6974^\circ\text{C}$ | **0.6452°C** | **B11** |
| **Thermocline (50–200m)** | 1,262 | $0.9096^\circ\text{C}$ | **1.4481°C** | $1.5390^\circ\text{C}$ | $1.5283^\circ\text{C}$ | $1.5674^\circ\text{C}$ | **B8** |
| **Deep Ocean (300–1000m)**| 1,277 | $0.4286^\circ\text{C}$ | **0.9645°C** | $1.4507^\circ\text{C}$ | $1.4507^\circ\text{C}$ | $1.4221^\circ\text{C}$ | **B8** |

### 4.3 Findings from the Direct ARGO Evaluation
1. **Certified B8's Superiority is Confirmed Against Genuine In-Situ Data**:
   - B8 achieves an in-situ RMSE of **$1.1763^\circ\text{C}$**, outperforming Hybrid D1 ($1.4128^\circ\text{C}$) and B11 ($1.4154^\circ\text{C}$) by nearly **$0.24^\circ\text{C}$**.
   - B8's overall in-situ bias is nearly zero ($+0.0533^\circ\text{C}$), whereas B10, Hybrid D1, and B11 all show substantial cold biases ($-0.32^\circ\text{C}$ to $-0.36^\circ\text{C}$).
2. **Deep Cold Bias of Climatology-Residual Models**:
   - In deep water ($300\text{--}1000\text{ m}$), B10, Hybrid D1, and B11 show a severe cold bias of **$-0.63^\circ\text{C}$ to $-0.67^\circ\text{C}$** against in-situ ARGO sensors.
   - B8's deep in-situ bias is only **$+0.0470^\circ\text{C}$** with RMSE $0.9645^\circ\text{C}$ (vs $1.42\text{--}1.45^\circ\text{C}$ for the others).
3. **Independent Confirmation of B11's Surface Advantage**:
   - In the surface mixed layer ($0\text{--}30\text{ m}$), B11 achieves the lowest observational error against ARGO floats (**$0.6452^\circ\text{C}$** RMSE, bias $-0.0692^\circ\text{C}$), beating B8's $0.7268^\circ\text{C}$.
   - This proves that B11's direct surface head captures genuine physical surface variations better than B8, even though its overall water-column performance degrades.

---

## 5. SECTION D: PRECISE SCIENTIFIC CONCLUSIONS

### 5.1 What the Evidence Proves
1. **Overall Performance**: Certified B8 is the best overall performing candidate across both GLORYS reanalysis targets ($0.8484^\circ\text{C}$ depth RMSE) and direct in-situ ARGO float profiles ($1.1763^\circ\text{C}$ RMSE) on the 2019 independent evaluation.
2. **Depth Granularity**: B8 does **not** outperform all models at every depth:
   - In the mixed layer ($0\text{--}30\text{ m}$), B11 is systematically more accurate than B8 by $0.03\text{--}0.04^\circ\text{C}$ against GLORYS and by $0.08^\circ\text{C}$ against ARGO.
   - In the thermocline ($50\text{--}200\text{ m}$) and deep ocean ($300\text{--}1000\text{ m}$), B8 decisively outperforms B10, Hybrid D1, and B11 by $0.30\text{--}0.56^\circ\text{C}$.
3. **Physical Hypothesis Status**:
   - The climatology-mismatch mechanism (anchoring subsurface residual heads to a static 2020 background during an anomalous 2019 IOD event) is a **physically plausible, highly supported interpretation**, not formal causal mathematical proof.
   - It explains why residual heads collapse to the climatology prior when surface-to-deep correlations are low.
4. **Comparison with 2020 Certified Benchmark**:
   - B8's 2019 numerical depth RMSE of **$0.8484^\circ\text{C}$** is numerically lower than the certified 2020 test benchmark of **$0.9800^\circ\text{C}$**.
   - However, this cannot be claimed as a direct "improvement in model skill" because the 2020 test partition evaluated a distinct 53-day late-year period (Days 313–365, November–December) in a leap year, whereas 2019 Evaluation A spans 252 days from January to September.
   - Rather, the 2019 result proves **model resilience and stable transferability** across climate states.

### 5.2 Artifact Traceability
- Raw Collocation Dataset: [`data/processed/argo_collocated_predictions_2019.csv`](file:///C:/Users/ASUS/Downloads/code/data/processed/argo_collocated_predictions_2019.csv)
- Machine-Readable ARGO Metrics: [`results/2019/argo_ml_collocation_metrics.json`](file:///C:/Users/ASUS/Downloads/code/results/2019/argo_ml_collocation_metrics.json)
- Main 2019 Report: [`reports/exploratory/GENERALIZATION_2019_REPORT.md`](file:///C:/Users/ASUS/Downloads/code/reports/exploratory/GENERALIZATION_2019_REPORT.md)
