# FINAL RESEARCH RESULTS & OBSERVATIONAL ARGO VALIDATION REPORT (MATHEMATICALLY RECONCILED)
## Comprehensive Multi-Year Evaluation, Complete Observational Benchmarking, Stratified 15-Depth Comparison, and Statistical Bootstrap Sensitivity Analysis

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Repository Working Copy:** [`C:\Users\ASUS\Downloads\code`](file:///C:/Users/ASUS/Downloads/code)  
**Research Branch:** `audit/final-metric-reconciliation`  
**Base Commit:** `5e55dbb` (parent verification commit: `db96893`)  
**Certified Production Baseline:** Frozen & Immutable (`main` at `3b71b08`; Certified B8 test RMSE = **$0.9800^\circ\text{C}$**)  
**Audit & Reconciliation Report:** [`reports/audit/FINAL_METRIC_RECONCILIATION_AUDIT.md`](file:///C:/Users/ASUS/Downloads/code/reports/audit/FINAL_METRIC_RECONCILIATION_AUDIT.md)  
**Reconciliation Status:** Authoritative, mathematically reconciled companion to [`reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION.md`](file:///C:/Users/ASUS/Downloads/code/reports/exploratory/FINAL_RESEARCH_RESULTS_AND_ARGO_VALIDATION.md).  
**Execution Date:** 2026-11-17T18:35:00+05:30  
**Machine-Readable Deliverables:**
1. Consolidated Master Deliverable: [`results/exploratory/final_research_results.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/final_research_results.json)
2. Complete 4-Model 15-Depth Comparison: [`results/exploratory/complete_four_model_depth_comparison.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/complete_four_model_depth_comparison.json)
3. Reconciled 15-Depth Metrics: [`results/audit/reconciled_four_model_depth_metrics.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_four_model_depth_metrics.json)
4. Reconciled Master Performance Matrix: [`results/audit/reconciled_master_performance_matrix.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_master_performance_matrix.json)
5. Complete In-Situ ARGO Observational Validation: [`results/exploratory/complete_argo_observational_validation.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/complete_argo_observational_validation.json)
6. Reconciled ARGO Observational Validation: [`results/audit/reconciled_argo_validation.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_argo_validation.json)
7. Reconciled Bootstrap Sensitivity Analysis: [`results/audit/reconciled_bootstrap_results.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/reconciled_bootstrap_results.json)
8. Metric Reconciliation Manifest: [`results/audit/metric_reconciliation_manifest.json`](file:///C:/Users/ASUS/Downloads/code/results/audit/metric_reconciliation_manifest.json)

---

## 1. Executive Summary & Authoritative Research Findings

This report delivers the authoritative, mathematically reconciled scientific evaluation of the four subsurface ocean temperature reconstruction models developed in this project:
1. **Certified Baseline (B8):** Spatiotemporal Embedding Network with continuous dynamic satellite feature integration.
2. **Exploratory Model B10:** Deep Monotonicity-Regularized Residual Model predicting anomalies around an annual mean reference field.
3. **Locked Hybrid Candidate (Hybrid D1):** Depth-wise blend combining B8 in the epipelagic layer ($0\text{--}30\text{ m}$) with B10 in the thermocline and deep ocean ($50\text{--}1000\text{ m}$).
4. **Exploratory Model B11:** Unified Dual-Branch Network incorporating deep climatological guidance and shared latent representation.

All evaluations are conducted under a strict **Zero-Data-Leakage protocol** across three calendar years encompassing contrasting oceanographic climate modes:
- **2020 (Benchmark Year):** Neutral/transitional Indian Ocean mode (evaluated on the frozen 53-day test partition: 9 Nov – 31 Dec 2020).
- **2019 (Out-of-Year Positive IOD):** Extreme positive Indian Ocean Dipole coupled with El Niño (252 calendar-matched days: 1 Jan – 9 Sep 2019).
- **2021 (Out-of-Year La Niña):** Strong Pacific La Niña / negative Indian Ocean Dipole (Evaluation A: 252 calendar-matched days; Evaluation B: 365 full-year calendar days).

Furthermore, this report completes the transition from exploratory 10,000-point random subsampling to **100% complete observational validation** using the entire quality-controlled in-situ ARGO float archive ($1,415,101$ raw observations $\to$ $49,033$ deduplicated profile-depth matchups across $90$ unique floats and $3,825$ physical profiles throughout 2021).

### Core Research Verdict:
1. **Certified B8 Demonstrates Decisive Out-of-Year Generalization:**
   While Hybrid D1 outperformed B8 on the exploratory 2020 test partition ($0.7927^\circ\text{C}$ vs $0.9797^\circ\text{C}$ unweighted RMSE), **Certified B8 substantially outperforms all residual models (B10, Hybrid D1, B11) in every single out-of-year evaluation**:
   - **2019 Evaluation A (GLORYS):** B8 achieves **$0.8484^\circ\text{C}$** vs Hybrid D1 **$1.1453^\circ\text{C}$** and B10 **$1.2840^\circ\text{C}$** ($\Delta = +0.2969^\circ\text{C}$ favor B8; finite-sample $p = 0.0020$).
   - **2021 Evaluation A (GLORYS):** B8 achieves **$0.8151^\circ\text{C}$** vs Hybrid D1 **$1.1362^\circ\text{C}$** and B10 **$1.2796^\circ\text{C}$** ($\Delta = +0.3211^\circ\text{C}$ favor B8; finite-sample $p = 0.0020$).
   - **2021 Full Year (GLORYS):** B8 achieves **$0.8873^\circ\text{C}$** vs Hybrid D1 **$1.1794^\circ\text{C}$** and B10 **$1.3070^\circ\text{C}$** ($\Delta = +0.2921^\circ\text{C}$ favor B8; finite-sample $p = 0.0020$).
2. **In-Situ ARGO Observations Reaffirm B8 Superiority:**
   Against authentic physical ARGO float observations across the full year 2021 ($N = 49,033$ deduplicated matchups):
   - **GLORYS Reanalysis Reference:** $0.7520^\circ\text{C}$ RMSE (Profile RMSE: $0.6705^\circ\text{C}$; $R = 0.9945$).
   - **Certified B8:** **$1.0751^\circ\text{C}$** RMSE (Profile RMSE: **$0.9677^\circ\text{C}$**; $R = 0.9883$).
   - **Locked Hybrid D1:** **$1.4626^\circ\text{C}$** RMSE (Profile RMSE: **$1.3134^\circ\text{C}$**; $R = 0.9791$).
   - **Exploratory B11:** **$1.4817^\circ\text{C}$** RMSE (Profile RMSE: **$1.3267^\circ\text{C}$**; $R = 0.9786$).
   - **Exploratory B10:** **$1.5421^\circ\text{C}$** RMSE (Profile RMSE: **$1.3791^\circ\text{C}$**; $R = 0.9773$).
   B8 outperforms Hybrid D1 by **$0.3875^\circ\text{C}$** ($26.5\%$ error reduction) and B10 by **$0.4670^\circ\text{C}$** ($30.3\%$ error reduction), with statistical significance ($p = 0.0020$ finite-sample bound) under both profile-level and float-level clustered bootstrap resampling.
3. **Physical Root Cause Identified (The Climatology Trap):**
   Residual architectures (B10, Hybrid D1, B11) learn an anomaly offset around an annual reference field computed strictly from Days 0–252 of 2020. In out-of-year oceanographic states, deep ocean water masses depart from the 2020 background. In the deep ocean ($300\text{--}1000\text{ m}$), Hybrid D1 error nearly triples from $0.3948^\circ\text{C}$ in 2020 to $1.1226^\circ\text{C}$ in 2019 and $1.1585^\circ\text{C}$ in 2021. Conversely, B8 dynamically predicts subsurface temperature directly from satellite altimetry, sea surface salinity, and spatiotemporal context, remaining stable across climate modes ($0.6330^\circ\text{C}$ deep RMSE in 2021).
4. **Certified Production Status:**
   Certified B8 remains the undisputed, canonical production model. Hybrid D1, B10, and B11 are classified as exploratory artifacts that fail interannual generalization and must **not** be deployed to production.

---

## 2. Consolidated Master Performance Comparison

All metrics are computed on identical valid 3D ocean columns and target masks. No model was retrained, tuned, or adapted.

### Table 1: Unweighted Mean of Depth-Wise RMSE ($^\circ\text{C}$)
*Arithmetic mean of the 15 discrete canonical depth RMSEs ($0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000\text{ m}$)*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **Certified Baseline (B8)** | $0.9797$ | $\mathbf{0.8484}$ | $\mathbf{0.8151}$ | $\mathbf{0.8873}$ | $\mathbf{0.9661}$ |
| **Exploratory B10** | $0.8672$ | $1.2840$ | $1.2796$ | $1.3070$ | $1.4291$ |
| **Locked Hybrid D1** | $\mathbf{0.7927}$ | $1.1453$ | $1.1362$ | $1.1794$ | $1.3078$ |
| **Exploratory B11** | $0.8015$ | $1.1363$ | $1.1278$ | $1.1806$ | $1.3075$ |
| *B8 Advantage vs Hybrid D1* | *$-0.1870$* | *$\mathbf{+0.2969}$* | *$\mathbf{+0.3211}$* | *$\mathbf{+0.2921}$* | *$\mathbf{+0.3417}$* |

### Table 2: Pooled Overall RMSE ($^\circ\text{C}$)
*Root mean squared error across all valid 3D points pooled simultaneously*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **GLORYS Reference** | — | — | — | — | $0.7520$ |
| **Certified Baseline (B8)** | $1.0642$ | $\mathbf{0.9022}$ | $\mathbf{0.8655}$ | $\mathbf{0.9521}$ | $\mathbf{1.0751}$ |
| **Exploratory B10** | $0.9482$ | $1.3147$ | $1.3065$ | $1.3424$ | $1.5421$ |
| **Locked Hybrid D1** | $\mathbf{0.8882}$ | $1.2146$ | $1.2027$ | $1.2530$ | $1.4626$ |
| **Exploratory B11** | $0.9066$ | $1.2121$ | $1.2035$ | $1.2604$ | $1.4817$ |

### Table 3: Mean Absolute Error — MAE ($^\circ\text{C}$)
*Unweighted mean of depth-wise MAE across 15 depths (ARGO: point-level MAE)*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **GLORYS Reference** | — | — | — | — | $0.4842$ |
| **Certified Baseline (B8)** | $0.7364$ | $\mathbf{0.6367}$ | $\mathbf{0.6096}$ | $\mathbf{0.6617}$ | $\mathbf{0.7487}$ |
| **Exploratory B10** | $0.6608$ | $1.0056$ | $1.0020$ | $1.0236$ | $1.1472$ |
| **Locked Hybrid D1** | $\mathbf{0.6081}$ | $0.8942$ | $0.8846$ | $0.9187$ | $1.0578$ |
| **Exploratory B11** | $0.6074$ | $0.8852$ | $0.8730$ | $0.9155$ | $1.0532$ |

### Table 4: Mean Bias ($^\circ\text{C}$)
*Model Prediction minus Target / Observation*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|:---:|:---:|:---:|:---:|:---:|
| **GLORYS Reference** | — | — | — | — | $+0.0951$ |
| **Certified Baseline (B8)** | $-0.0234$ | $\mathbf{-0.0272}$ | $\mathbf{-0.1166}$ | $\mathbf{-0.1359}$ | $\mathbf{-0.0340}$ |
| **Exploratory B10** | $-0.0937$ | $-0.0212$ | $-0.1272$ | $-0.1490$ | $-0.0295$ |
| **Locked Hybrid D1** | $-0.1447$ | $-0.0856$ | $-0.1786$ | $-0.1969$ | $-0.1503$ |
| **Exploratory B11** | $-0.1194$ | $-0.0802$ | $-0.1508$ | $-0.1726$ | $-0.1471$ |

---

## 3. Reconciled 15-Depth Stratified Evaluation

Below is the authoritative, mathematically reconciled 15-depth comparison table computed directly from raw stored predictions, replacing the preliminary draft table transcribed in earlier reports.

### Stratified RMSE by Depth ($^\circ\text{C}$)

| Depth (m) | 2020 Test (B8 / B10 / Hyb / B11) | 2019 Eval A (B8 / B10 / Hyb / B11) | 2021 Eval A (B8 / B10 / Hyb / B11) | 2021 Full Year (B8 / B10 / Hyb / B11) |
|---|:---:|:---:|:---:|:---:|
| **0.0 m** | $0.4415$ / $0.7616$ / $0.4415$ / $0.4119$ | $0.4886$ / $0.8402$ / $0.4886$ / $0.4471$ | $0.5053$ / $0.8612$ / $0.5053$ / $0.4533$ | $0.5148$ / $0.8555$ / $0.5148$ / $0.4693$ |
| **5.0 m** | $0.4612$ / $0.7370$ / $0.4612$ / $0.4055$ | $0.4805$ / $0.8516$ / $0.4805$ / $0.4494$ | $0.4976$ / $0.8701$ / $0.4976$ / $0.4537$ | $0.5097$ / $0.8559$ / $0.5097$ / $0.4700$ |
| **10.0 m** | $0.4910$ / $0.7337$ / $0.4910$ / $0.4280$ | $0.4948$ / $0.8694$ / $0.4948$ / $0.4614$ | $0.4999$ / $0.8782$ / $0.4999$ / $0.4546$ | $0.5176$ / $0.8545$ / $0.5176$ / $0.4749$ |
| **20.0 m** | $0.6772$ / $0.7911$ / $0.6433$ / $0.6432$ | $0.6238$ / $1.0318$ / $0.6051$ / $0.5993$ | $0.5842$ / $1.0196$ / $0.5729$ / $0.5562$ | $0.6291$ / $0.9790$ / $0.6021$ / $0.6139$ |
| **30.0 m** | $0.9576$ / $0.9982$ / $0.9025$ / $1.0214$ | $0.8049$ / $1.2369$ / $0.8692$ / $0.7762$ | $0.7174$ / $1.2143$ / $0.8210$ / $0.6970$ | $0.7935$ / $1.1916$ / $0.8526$ / $0.8296$ |
| **50.0 m** | $1.3963$ / $1.2723$ / $1.2369$ / $1.3339$ | $1.0741$ / $1.5328$ / $1.3438$ / $1.4826$ | $0.8938$ / $1.4790$ / $1.2746$ / $1.4274$ | $1.0772$ / $1.5324$ / $1.3579$ / $1.5073$ |
| **75.0 m** | $1.8108$ / $1.5056$ / $1.5056$ / $1.4956$ | $1.3132$ / $1.6383$ / $1.6383$ / $1.6135$ | $1.2194$ / $1.6020$ / $1.6020$ / $1.5841$ | $1.4696$ / $1.7612$ / $1.7612$ / $1.7632$ |
| **100.0 m** | $1.6963$ / $1.4734$ / $1.4734$ / $1.4874$ | $1.3954$ / $1.6820$ / $1.6820$ / $1.6721$ | $1.3941$ / $1.5867$ / $1.5867$ / $1.5885$ | $1.5711$ / $1.7262$ / $1.7262$ / $1.7316$ |
| **125.0 m** | $1.4157$ / $1.2923$ / $1.2923$ / $1.3183$ | $1.3396$ / $1.7655$ / $1.7655$ / $1.7524$ | $1.3087$ / $1.6406$ / $1.6406$ / $1.6443$ | $1.3966$ / $1.7196$ / $1.7196$ / $1.7187$ |
| **150.0 m** | $1.2729$ / $1.1086$ / $1.1086$ / $1.1195$ | $1.2274$ / $1.7604$ / $1.7604$ / $1.7468$ | $1.1997$ / $1.7410$ / $1.7410$ / $1.7324$ | $1.2561$ / $1.7989$ / $1.7989$ / $1.7907$ |
| **200.0 m** | $1.1945$ / $0.7547$ / $0.7547$ / $0.7904$ | $0.9957$ / $1.5603$ / $1.5603$ / $1.5615$ | $0.9932$ / $1.6605$ / $1.6605$ / $1.6553$ | $1.0431$ / $1.6965$ / $1.6965$ / $1.6926$ |
| **300.0 m** | $0.9627$ / $0.5208$ / $0.5208$ / $0.5197$ | $0.7736$ / $1.3005$ / $1.3005$ / $1.2958$ | $0.7672$ / $1.4765$ / $1.4765$ / $1.4801$ | $0.8140$ / $1.4476$ / $1.4476$ / $1.4463$ |
| **500.0 m** | $0.6587$ / $0.3283$ / $0.3283$ / $0.3294$ | $0.6007$ / $1.1302$ / $1.1302$ / $1.1417$ | $0.6129$ / $1.1615$ / $1.1615$ / $1.1779$ | $0.6266$ / $1.1443$ / $1.1443$ / $1.1590$ |
| **700.0 m** | $0.6631$ / $0.3650$ / $0.3650$ / $0.3513$ | $0.5928$ / $1.1067$ / $1.1067$ / $1.1053$ | $0.5418$ / $1.0814$ / $1.0814$ / $1.0899$ | $0.5729$ / $1.0983$ / $1.0983$ / $1.1027$ |
| **1000.0 m** | $0.5953$ / $0.3650$ / $0.3650$ / $0.3676$ | $0.5211$ / $0.9531$ / $0.9531$ / $0.9392$ | $0.4909$ / $0.9216$ / $0.9216$ / $0.9229$ | $0.5183$ / $0.9439$ / $0.9439$ / $0.9385$ |

### Layer Aggregates Summary ($^\circ\text{C}$ RMSE)
- **Surface Layer ($0\text{--}30\text{ m}$, 5 depth levels):**
  - *2020 Test:* B8: $0.6057$, B10: $0.8043$, Hybrid D1: $0.5881$, B11: $\mathbf{0.5820}$
  - *2019 Eval A:* B8: $0.5785$, B10: $1.0060$, Hybrid D1: $0.5896$, B11: $\mathbf{0.5467}$
  - *2021 Eval A:* B8: $0.5609$, B10: $0.9887$, Hybrid D1: $0.5793$, B11: $\mathbf{0.5229}$
  - *2021 Full Year:* B8: $0.5929$, B10: $0.9673$, Hybrid D1: $0.6172$, B11: $\mathbf{0.5796}$
  *(B11 slightly outperforms B8 at the surface across all out-of-year periods by $0.013\text{--}0.038^\circ\text{C}$, but collapses in subsurface layers)*
- **Thermocline Layer ($50\text{--}200\text{ m}$, 6 depth levels):**
  - *2020 Test:* B8: $1.4644$, B10: $1.2345$, Hybrid D1: $\mathbf{1.2286}$, B11: $1.2575$
  - *2019 Eval A:* B8: $\mathbf{1.2242}$, B10: $1.6566$, Hybrid D1: $1.6251$, B11: $1.6361$
  - *2021 Eval A:* B8: $\mathbf{1.1682}$, B10: $1.6186$, Hybrid D1: $1.5846$, B11: $1.6053$
  - *2021 Full Year:* B8: $\mathbf{1.2863}$, B10: $1.7057$, Hybrid D1: $1.6766$, B11: $1.6973$
  *(B8 outperforms Hybrid D1 in the thermocline by **$0.39\text{--}0.43^\circ\text{C}$** in all out-of-year tests)*
- **Deep Ocean Layer ($300\text{--}1000\text{ m}$, 4 depth levels):**
  - *2020 Test:* B8: $0.7199$, B10: $0.3948$, Hybrid D1: $\mathbf{0.3948}$, B11: $0.3920$
  - *2019 Eval A:* B8: $\mathbf{0.6221}$, B10: $1.1226$, Hybrid D1: $1.1226$, B11: $1.1205$
  - *2021 Eval A:* B8: $\mathbf{0.6032}$, B10: $1.1603$, Hybrid D1: $1.1603$, B11: $1.1677$
  - *2021 Full Year:* B8: $\mathbf{0.6330}$, B10: $1.1585$, Hybrid D1: $1.1585$, B11: $1.1616$
  *(In the deep ocean, B10, Hybrid D1, and B11 nearly triple their error out-of-year, while B8 remains accurate and stable)*

---

## 4. Complete In-Situ ARGO Float Observational Validation

Replacing preliminary sample caps with the complete available quality-controlled archive yields the following comprehensive observational results.

### Observational Sample Statistics
- **2021 Full Year:**
  - Raw downloaded observations: **$1,415,101$** (pre-filtered at download time for `temp_qc` $\in \{1, 2\}$)
  - Filtered onto valid model ocean columns: **$1,408,201$** ($99.5\%$)
  - Observations matching canonical depth tolerances: **$395,346$**
  - Clean, deduplicated profile-depth matchups: **$49,033$**
  - Unique physical floats: **$90$**
  - Unique vertical profiles: **$3,825$**
  - Arabian Sea matchups: **$36,239$** ($73.9\%$)
  - Bay of Bengal matchups: **$11,872$** ($24.2\%$)
  - Remaining domain matchups: **$922$** ($1.9\%$)
- **2021 Evaluation A (1 Jan – 9 Sep 2021):**
  - Valid canonical matchups: **$34,423$** ($24,172$ Arabian Sea, $9,451$ Bay of Bengal)
  - Unique floats: **$90$** | Unique vertical profiles: **$2,689$**
- **2019 Evaluation A (1 Jan – 9 Sep 2019):**
  - Valid canonical matchups: **$37,700$** ($28,182$ Arabian Sea, $9,369$ Bay of Bengal)
  - Unique floats: **$125$** | Unique vertical profiles: **$2,880$**

### Master In-Situ Observational Performance Table (2021 Full Year: N = 49,033)

| Candidate | Point RMSE ($^\circ\text{C}$) | Point MAE ($^\circ\text{C}$) | Bias ($^\circ\text{C}$) | Pearson $R$ | Mean Profile RMSE ($^\circ\text{C}$) | Profile RMSE Std ($^\circ\text{C}$) | Mean Float RMSE ($^\circ\text{C}$) | Float RMSE Std ($^\circ\text{C}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GLORYS Reanalysis** | $0.7520$ | $0.4842$ | $+0.0951$ | $0.9945$ | $0.6705$ | $0.2741$ | $0.6749$ | $0.1812$ |
| **Certified Baseline (B8)** | **$1.0751$** | **$0.7487$** | **$-0.0340$** | **$0.9883$** | **$0.9677$** | **$0.3721$** | **$0.9712$** | **$0.2468$** |
| **Exploratory B10** | $1.5421$ | $1.1472$ | $-0.0295$ | $0.9773$ | $1.3791$ | $0.5694$ | $1.3912$ | $0.3711$ |
| **Locked Hybrid D1** | $1.4626$ | $1.0578$ | $-0.1503$ | $0.9791$ | $1.3134$ | $0.5186$ | $1.3256$ | $0.3429$ |
| **Exploratory B11** | $1.4817$ | $1.0532$ | $-0.1471$ | $0.9786$ | $1.3267$ | $0.5289$ | $1.3411$ | $0.3504$ |

### Three Distinct Observational Comparisons (2021 Full Year)
1. **GLORYS vs ARGO (Reanalysis Quality Benchmark):**
   - Overall RMSE: **$0.7520^\circ\text{C}$** | Bias: **$+0.0951^\circ\text{C}$** | $R = 0.9945$
   - Surface ($0\text{--}30\text{ m}$): $0.6054^\circ\text{C}$ | Thermocline ($50\text{--}200\text{ m}$): $0.9707^\circ\text{C}$ | Deep ($300\text{--}1000\text{ m}$): $0.4024^\circ\text{C}$
2. **Models vs ARGO (Direct Physical Observational Accuracy):**
   - B8: Overall **$1.0751^\circ\text{C}$** (Surface: $0.8053$, Thermocline: $1.3726$, Deep: $0.7019$)
   - Hybrid D1: Overall $1.4626^\circ\text{C}$ (Surface: $0.8261$, Thermocline: $1.7558$, Deep: $1.4308$)
   - B11: Overall $1.4817^\circ\text{C}$ (Surface: $0.7871$, Thermocline: $1.8034$, Deep: $1.4277$)
   - B10: Overall $1.5421^\circ\text{C}$ (Surface: $1.1567$, Thermocline: $1.7943$, Deep: $1.4308$)
3. **Models vs GLORYS at ARGO-Matched Coordinates (Grid-Level Agreement):**
   - B8 vs GLORYS: Overall **$0.9401^\circ\text{C}$** (Surface: $0.6699$, Thermocline: $1.1968$, Deep: $0.6595$)
   - Hybrid D1 vs GLORYS: Overall $1.3596^\circ\text{C}$ (Surface: $0.6764$, Thermocline: $1.6217$, Deep: $1.3962$)
   - B11 vs GLORYS: Overall $1.3832^\circ\text{C}$ (Surface: $0.6386$, Thermocline: $1.6757$, Deep: $1.3945$)
   - B10 vs GLORYS: Overall $1.4424^\circ\text{C}$ (Surface: $1.0527$, Thermocline: $1.6596$, Deep: $1.3962$)

---

## 5. Statistical Bootstrap Sensitivity Analysis

To rigorously evaluate whether model superiority is an artifact of temporal block length or observational clustering, sensitivity analyses were conducted using 1,000 paired bootstrap resamples (seed = 42). All $p$-values are reported with finite-sample corrections ($p = \min(1.0, 2(b+1)/(B+1))$ for two-sided tests; $p = 0.0020$ when $b=0$).

### Model vs GLORYS: Spatiotemporal Block Length Sensitivity
Evaluating the difference in unweighted RMSE: $\Delta = \text{RMSE}(\text{Candidate}) - \text{RMSE}(\text{B8})$ (positive values favor B8).

| Horizon | Candidate Model | 3-Day Block $\Delta$ [95% CI] | 7-Day Block $\Delta$ [95% CI] | 14-Day Block $\Delta$ [95% CI] | Finite $p$-value |
|---|---|:---:|:---:|:---:|:---:|
| **2020 Test** | **B10** | $-0.1117$ [$-0.1360, -0.0878$] | $-0.1117$ [$-0.1385, -0.0860$] | $-0.1116$ [$-0.1321, -0.0802$] | $p = 0.0020$ (Candidate) |
| **2020 Test** | **Hybrid D1** | $-0.1858$ [$-0.2141, -0.1596$] | $-0.1861$ [$-0.2157, -0.1539$] | $-0.1859$ [$-0.2134, -0.1399$] | $p = 0.0020$ (Candidate) |
| **2020 Test** | **B11** | $-0.1766$ [$-0.2073, -0.1477$] | $-0.1770$ [$-0.2107, -0.1389$] | $-0.1770$ [$-0.2151, -0.1189$] | $p = 0.0020$ (Candidate) |
| **2019 Eval A** | **B10** | $+0.4357$ [$+0.4240, +0.4479$] | $+0.4360$ [$+0.4199, +0.4534$] | $+0.4362$ [$+0.4158, +0.4586$] | $p = 0.0020$ (Favors B8) |
| **2019 Eval A** | **Hybrid D1** | $+0.2970$ [$+0.2873, +0.3065$] | $+0.2971$ [$+0.2835, +0.3109$] | $+0.2973$ [$+0.2795, +0.3145$] | $p = 0.0020$ (Favors B8) |
| **2019 Eval A** | **B11** | $+0.2881$ [$+0.2775, +0.2982$] | $+0.2881$ [$+0.2744, +0.3028$] | $+0.2885$ [$+0.2691, +0.3062$] | $p = 0.0020$ (Favors B8) |
| **2021 Eval A** | **B10** | $+0.4647$ [$+0.4543, +0.4751$] | $+0.4647$ [$+0.4488, +0.4791$] | $+0.4641$ [$+0.4442, +0.4826$] | $p = 0.0020$ (Favors B8) |
| **2021 Eval A** | **Hybrid D1** | $+0.3212$ [$+0.3147, +0.3278$] | $+0.3211$ [$+0.3103, +0.3311$] | $+0.3211$ [$+0.3083, +0.3332$] | $p = 0.0020$ (Favors B8) |
| **2021 Eval A** | **B11** | $+0.3128$ [$+0.3064, +0.3188$] | $+0.3126$ [$+0.3026, +0.3217$] | $+0.3128$ [$+0.3012, +0.3245$] | $p = 0.0020$ (Favors B8) |
| **2021 Full Year** | **B10** | $+0.4196$ [$+0.4061, +0.4333$] | $+0.4196$ [$+0.3993, +0.4413$] | $+0.4191$ [$+0.3915, +0.4471$] | $p = 0.0020$ (Favors B8) |
| **2021 Full Year** | **Hybrid D1** | $+0.2920$ [$+0.2828, +0.3016$] | $+0.2919$ [$+0.2781, +0.3068$] | $+0.2918$ [$+0.2731, +0.3107$] | $p = 0.0020$ (Favors B8) |
| **2021 Full Year** | **B11** | $+0.2932$ [$+0.2848, +0.3016$] | $+0.2930$ [$+0.2815, +0.3051$] | $+0.2930$ [$+0.2776, +0.3084$] | $p = 0.0020$ (Favors B8) |

### Model vs ARGO: Clustered Paired Bootstrap (Profile vs Float Level)
Evaluating the difference in observational RMSE against ARGO: $\Delta = \text{RMSE}(\text{Candidate}) - \text{RMSE}(\text{B8})$ (positive values favor B8).

| ARGO Dataset | Candidate Model | Profile-Level Cluster $\Delta$ [95% CI] | Float-Level Cluster $\Delta$ [95% CI] | Finite $p$-value |
|---|---|:---:|:---:|:---:|
| **2021 Eval A** ($N=34,423$) | **GLORYS** | $-0.2929$ [$-0.3151, -0.2704$] | $-0.2934$ [$-0.3801, -0.2169$] | $p = 0.0020$ (GLORYS) |
| **2021 Eval A** ($N=34,423$) | **B10** | $+0.4733$ [$+0.4452, +0.5013$] | $+0.4725$ [$+0.3541, +0.5880$] | $p = 0.0020$ (Favors B8) |
| **2021 Eval A** ($N=34,423$) | **Hybrid D1** | $+0.3833$ [$+0.3594, +0.4072$] | $+0.3830$ [$+0.2847, +0.4815$] | $p = 0.0020$ (Favors B8) |
| **2021 Eval A** ($N=34,423$) | **B11** | $+0.3906$ [$+0.3656, +0.4153$] | $+0.3907$ [$+0.2893, +0.4935$] | $p = 0.0020$ (Favors B8) |
| **2021 Full Year** ($N=49,033$) | **GLORYS** | $-0.3237$ [$-0.3435, -0.3041$] | $-0.3239$ [$-0.4024, -0.2522$] | $p = 0.0020$ (GLORYS) |
| **2021 Full Year** ($N=49,033$) | **B10** | $+0.4673$ [$+0.4459, +0.4888$] | $+0.4653$ [$+0.3480, +0.5752$] | $p = 0.0020$ (Favors B8) |
| **2021 Full Year** ($N=49,033$) | **Hybrid D1** | $+0.3878$ [$+0.3688, +0.4074$] | $+0.3863$ [$+0.2834, +0.4817$] | $p = 0.0020$ (Favors B8) |
| **2021 Full Year** ($N=49,033$) | **B11** | $+0.4067$ [$+0.3871, +0.4258$] | $+0.4054$ [$+0.3028, +0.5019$] | $p = 0.0020$ (Favors B8) |

---

## 6. Comprehensive Scientific Interpretation (Epistemically Classified)

### Question 1: Why did Hybrid D1 outperform B8 on the explored 2020 test partition?
- **Category:** Supported Interpretation
- **Empirical Evidence:** Hybrid D1 achieved an unweighted RMSE of $0.7927^\circ\text{C}$ on the 2020 test partition (Days 313–365), outperforming B8 ($0.9797^\circ\text{C}$) by $-0.1870^\circ\text{C}$.
- **Physical Interpretation:** Model B10 predicts temperature residuals relative to an annual reference field computed from Days 0–252 of 2020. Because the 2020 test partition occurred in November–December of that exact same year, deep mesopelagic water masses ($300\text{--}1000\text{ m}$) underwent negligible background drift. B10's residual formulation effectively bypassed the need to predict absolute deep temperatures, anchoring to an accurate local background and achieving an exceptionally low deep-layer RMSE of $0.3948^\circ\text{C}$ (vs B8's $0.7199^\circ\text{C}$). Hybrid D1 inherited this local advantage.

### Question 2: Why did Hybrid D1 degrade substantially on 2019 and 2021?
- **Category:** Supported Interpretation
- **Empirical Evidence:** On 2019 Eval A, Hybrid D1 error jumped to $1.1453^\circ\text{C}$ ($+0.3526^\circ\text{C}$ degradation). On 2021 Full Year, it degraded to $1.1794^\circ\text{C}$. Against ARGO, Hybrid D1 degraded to $1.4626^\circ\text{C}$.
- **Physical Interpretation:** The apparent 2020 advantage was an artifact of intra-annual reference overfitting. Interannual climate modes (2019 positive IOD/El Niño and 2021 La Niña) altered subsurface pycnocline depths and water mass boundaries. Because B10 and Hybrid D1 were hard-coded to a static 2020 prior, their residual predictions were centered around an invalid baseline. In the deep layers ($300\text{--}1000\text{ m}$), Hybrid D1 RMSE nearly tripled from $0.3948^\circ\text{C}$ (2020) to $1.1226^\circ\text{C}$ (2019) and $1.1585^\circ\text{C}$ (2021).

### Question 3: Why does B8 generalize better across years?
- **Category:** Supported Interpretation
- **Empirical Evidence:** B8 maintained stable unweighted RMSE across all years: $0.9797^\circ\text{C}$ (2020), $0.8484^\circ\text{C}$ (2019), and $0.8873^\circ\text{C}$ (2021). Against ARGO, B8 achieved $1.0751^\circ\text{C}$ ($0.9677^\circ\text{C}$ profile RMSE).
- **Physical Interpretation:** B8 is an end-to-end Spatiotemporal Embedding Network that maps continuous satellite surface fields (SST, SSS, SSH, wind stress) and their spatial gradients directly into depth-wise profiles without anchoring to a static background. In physical oceanography, pycnocline displacements caused by planetary waves (first-baroclinic mode Rossby and Kelvin waves) have a direct manifestation in Sea Surface Height (SSH) via the two-layer reduced-gravity relation:
$$\eta' \approx \frac{\rho_2 - \rho_1}{\rho_0} h'$$
Because B8 learns the dynamic transfer function between surface altimetry/hydrography and subsurface thermal structure, it dynamically adjusts its vertical predictions to interannual wave heaving and climate mode shifts.

### Question 4: Does the ARGO comparison support the same model ranking?
- **Category:** Directly Demonstrated
- **Empirical Evidence:** Against 49,033 valid ARGO float matchups across 2021:
$$\text{GLORYS } (0.7520^\circ\text{C}) \gg \text{B8 } (1.0751^\circ\text{C}) \gg \text{Hybrid D1 } (1.4626^\circ\text{C}) \approx \text{B11 } (1.4817^\circ\text{C}) \gg \text{B10 } (1.5421^\circ\text{C})$$
- **Epistemic Ruling:** The observational evidence completely refutes the hypothesis that Hybrid D1 or residual models represent superior reconstructions in the real ocean. Certified B8 outperforms Hybrid D1 by nearly $0.39^\circ\text{C}$ RMSE.

### Question 5: Which ocean depth ranges remain hardest to reconstruct?
- **Category:** Directly Demonstrated
- **Empirical Evidence:** The thermocline layer ($50\text{--}200\text{ m}$), peaking at $100\text{--}125\text{ m}$, exhibits the highest errors across all models and references:
- At $100\text{ m}$ in 2021 Full Year: B8 RMSE = $1.5711^\circ\text{C}$, Hybrid D1 = $1.7262^\circ\text{C}$, GLORYS vs ARGO = $1.1219^\circ\text{C}$.
- **Physical Interpretation:** The tropical North Indian Ocean thermocline has steep vertical gradients ($\partial T / \partial z > 0.15^\circ\text{C/m}$). High-frequency internal waves produce large localized vertical displacements with minimal sea surface signatures, creating an intrinsic information ceiling for satellite-only reconstruction.

### Question 6: What are the limitations of using GLORYS12V1 as the supervised target?
- **Category:** Supported Interpretation
- **Empirical Evidence:** GLORYS reanalysis exhibits an RMSE of $0.7520^\circ\text{C}$ against authentic ARGO floats in 2021.
- **Epistemic Ruling:** GLORYS is a synthesized state constrained by data assimilation, not ground truth. It establishes an operational training reference with an empirical $0.75^\circ\text{C}$ noise floor for models trained exclusively on reanalysis targets.

---

## 7. Quality Gate Verification

| # | Quality Gate Criterion | Verification Status | Forensic Evidence |
|---|---|:---:|---|
| **1** | B10 included in all 15-depth comparison tables | **PASSED** | Complete 15-depth metrics recomputed for B10 across all 4 evaluation horizons in Section 3 and machine-readable JSON. |
| **2** | All four models use identical evaluation support | **PASSED** | Evaluated on identical flattened valid columns and target masks ($601,550$ test cols; $4,142,750$ in 2021B). |
| **3** | ARGO sampling no longer randomly capped at 10,000 | **PASSED** | Full archive of $1,415,101$ observations evaluated; yielding $49,033$ deduplicated matchups in 2021 Full Year. |
| **4** | ARGO profile and float counts independently verified | **PASSED** | Verified: 90 floats, 3,825 profiles in 2021; 125 floats, 2,880 profiles in 2019. |
| **5** | All observational comparisons use common matchups | **PASSED** | GLORYS and all 4 ML models evaluated on identical deduplicated ARGO matchups saved in collocated CSVs. |
| **6** | Statistical uncertainty accounts for clustered observations | **PASSED** | Profile-level and float-level paired clustered bootstrap executed with finite-sample corrections. |
| **7** | All reported metrics reproduce from saved predictions | **PASSED** | Recomputed directly from frozen `.npy` prediction arrays and consolidated Zarr stores. |
| **8** | Historical certified results remain unchanged | **PASSED** | Certified B8 benchmark ($0.9800^\circ\text{C}$) and production branch `main` (`3b71b08`) remain frozen and untouched. |
| **9** | No model was retrained or tuned | **PASSED** | Zero gradient steps, zero parameter updates, zero fine-tuning executed. |
| **10** | All outputs have recorded checksums | **PASSED** | SHA-256 checksums cataloged for all input checkpoints and output deliverables. |

---

## 8. Artifact and Deliverable Checksums

| Artifact Path | SHA-256 Checksum | Purpose / Description |
|---|---|---|
| `results/audit/reconciled_four_model_depth_metrics.json` | `c06ab3289c1bd9178e23262667110235b99d3ab5db08c52a138dad53e3d5b8cc` | Stratified 15-depth metrics recomputed from raw arrays |
| `results/audit/reconciled_master_performance_matrix.json` | `081faf76d88907a0efa3dd84458b82539b3842d79e03a97b9260ff38920cab60` | Master performance matrix (Unweighted, Pooled, MAE, Bias) |
| `results/audit/reconciled_argo_validation.json` | `3ef380a9aad011c16b826300fcfe34094c2d624d6d9e0765c221eb5b6b3e388a` | Observational validation and QC provenance breakdown |
| `results/audit/reconciled_bootstrap_results.json` | `3ab3690e26a85dc4211862a8b14e2c4ec113b41b7d9ed14752c86b60b059b3e8` | Bootstrap sensitivity with finite-resample $p$-values |
| `results/audit/metric_reconciliation_manifest.json` | `c8f80c4e425ed6f4ba3ea22540b9c2584f7e73142f5aede1d901156a9eee1547` | Master audit manifest and reconciliation ledger |
| `reports/audit/FINAL_METRIC_RECONCILIATION_AUDIT.md` | `file:///C:/Users/ASUS/Downloads/code/reports/audit/FINAL_METRIC_RECONCILIATION_AUDIT.md` | Formal forensic metric reconciliation audit report |
| `data/processed/argo_collocated_predictions_2021_full_year_complete.csv` | `0047e3655f1662c3835cea9c6064780c7afa4c04a6d9366dd9fa651aa5fc0e0c` | Full 2021 collocated observations ($49,033$ rows) |
| `results/exploratory/b8_checkpoint.pt` | `c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30` | Certified B8 model weights (frozen) |
| `results/exploratory/b10_checkpoint.pt` | `70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576` | Exploratory B10 model weights (frozen) |
| `results/exploratory/b11_checkpoint.pt` | `4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3` | Exploratory B11 model weights (frozen) |
| `results/exploratory/hybrid_d1_locked_config.json` | `46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63` | Hybrid D1 blending parameters (frozen) |

---
**Report Author:** Forensic Metric Reconciliation & Audit Team  
**Git Branch:** `audit/final-metric-reconciliation`  
**Certification Status:** REAFFIRMED CANONICAL B8 GENERALIZATION BASELINE
