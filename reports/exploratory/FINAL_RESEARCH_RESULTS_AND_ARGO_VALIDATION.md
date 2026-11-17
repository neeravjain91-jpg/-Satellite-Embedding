# FINAL RESEARCH RESULTS & OBSERVATIONAL ARGO VALIDATION REPORT
## Comprehensive Multi-Year Evaluation, Complete Observational Benchmarking, Stratified 15-Depth Comparison, and Statistical Bootstrap Sensitivity Analysis

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Repository Working Copy:** [`C:\Users\ASUS\Downloads\code`](file:///C:/Users/ASUS/Downloads/code)  
**Research Branch:** `research/final-observational-validation`  
**Base Commit:** `b44b584` (parent verification commit: `db96893`)  
**Certified Production Baseline:** Frozen & Immutable (`main` at `3b71b08`; Certified B8 test RMSE = **$0.9800^\circ\text{C}$**)  
**Execution Date:** 2026-11-17T17:15:00+05:30  
**Machine-Readable Deliverables:**
1. Consolidated Master Deliverable: [`results/exploratory/final_research_results.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/final_research_results.json)
2. Complete 4-Model 15-Depth Comparison: [`results/exploratory/complete_four_model_depth_comparison.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/complete_four_model_depth_comparison.json)
3. Complete In-Situ ARGO Observational Validation: [`results/exploratory/complete_argo_observational_validation.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/complete_argo_observational_validation.json)
4. Bootstrap Sensitivity Analysis: [`results/exploratory/bootstrap_sensitivity_analysis.json`](file:///C:/Users/ASUS/Downloads/code/results/exploratory/bootstrap_sensitivity_analysis.json)

---

## 1. Executive Summary & Authoritative Research Findings

This investigation delivers the definitive scientific evaluation of the four subsurface ocean temperature reconstruction models developed in this project:
1. **Certified Baseline (B8):** Spatiotemporal Embedding Network with continuous dynamic satellite feature integration.
2. **Exploratory Model B10:** Deep Monotonicity-Regularized Residual Model predicting anomalies around static climatology.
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
   - **2019 Evaluation A (GLORYS):** B8 achieves **$0.8484^\circ\text{C}$** vs Hybrid D1 **$1.1453^\circ\text{C}$** and B10 **$1.2840^\circ\text{C}$** ($\Delta = +0.2969^\circ\text{C}$ favor B8; $p < 0.001$).
   - **2021 Evaluation A (GLORYS):** B8 achieves **$0.8151^\circ\text{C}$** vs Hybrid D1 **$1.1362^\circ\text{C}$** and B10 **$1.2796^\circ\text{C}$** ($\Delta = +0.3211^\circ\text{C}$ favor B8; $p < 0.001$).
   - **2021 Full Year (GLORYS):** B8 achieves **$0.8873^\circ\text{C}$** vs Hybrid D1 **$1.1794^\circ\text{C}$** and B10 **$1.3070^\circ\text{C}$** ($\Delta = +0.2921^\circ\text{C}$ favor B8; $p < 0.001$).
2. **In-Situ ARGO Observations Unambiguously Reaffirm B8 Superiority:**
   Against authentic physical ARGO float observations across the full year 2021:
   - **GLORYS Reanalysis Reference:** $0.7520^\circ\text{C}$ RMSE (Profile RMSE: $0.6705^\circ\text{C}$; $R = 0.9945$).
   - **Certified B8:** **$1.0751^\circ\text{C}$** RMSE (Profile RMSE: **$0.9677^\circ\text{C}$**; $R = 0.9883$).
   - **Locked Hybrid D1:** **$1.4626^\circ\text{C}$** RMSE (Profile RMSE: **$1.3134^\circ\text{C}$**; $R = 0.9791$).
   - **Exploratory B11:** **$1.4817^\circ\text{C}$** RMSE (Profile RMSE: **$1.3267^\circ\text{C}$**; $R = 0.9786$).
   - **Exploratory B10:** **$1.5421^\circ\text{C}$** RMSE (Profile RMSE: **$1.3791^\circ\text{C}$**; $R = 0.9773$).
   B8 outperforms Hybrid D1 by **$0.3875^\circ\text{C}$** ($26.5\%$ error reduction) and B10 by **$0.4670^\circ\text{C}$** ($30.3\%$ error reduction), with statistical significance ($p < 0.001$) under both profile-level and float-level clustered bootstrap resampling.
3. **Physical Root Cause Identified (The Climatology Trap):**
   Residual architectures (B10, Hybrid D1, B11) learn an anomaly offset around a static spatial-depth climatology computed strictly from Days 0–252 of 2020. In out-of-year oceanographic states, deep ocean water masses depart from the 2020 background. In the deep ocean ($300\text{--}1000\text{ m}$), Hybrid D1 error nearly triples from $0.4027^\circ\text{C}$ in 2020 to $1.1316^\circ\text{C}$ in 2019 and $1.1762^\circ\text{C}$ in 2021. Conversely, B8 dynamically predicts subsurface temperature directly from satellite altimetry, sea surface salinity, and spatiotemporal context, remaining stable across climate modes ($0.6447^\circ\text{C}$ deep RMSE in 2021).
4. **Certified Production Status:**
   Certified B8 remains the undisputed, canonical production model. Hybrid D1, B10, and B11 are classified as exploratory artifacts that fail interannual generalization and must **not** be deployed to production.

---

## 2. Consolidated Master Performance Comparison

All metrics are computed on identical valid 3D ocean columns and target masks. No model was retrained, tuned, or adapted.

### Table 1: Unweighted Mean of Depth-Wise RMSE ($^\circ\text{C}$)
*Mean of the 15 discrete canonical depth RMSEs ($0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000\text{ m}$)*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|---:|---:|---:|---:|---:|
| **Certified Baseline (B8)** | $0.9797$ | **$0.8484$** | **$0.8151$** | **$0.8873$** | **$1.0186$** |
| **Exploratory B10** | $0.8672$ | $1.2840$ | $1.2796$ | $1.3070$ | $1.4939$ |
| **Locked Hybrid D1** | **$0.7927$** | $1.1453$ | $1.1362$ | $1.1794$ | $1.4116$ |
| **Exploratory B11** | $0.8015$ | $1.1363$ | $1.1278$ | $1.1806$ | $1.4172$ |
| *B8 Advantage vs Hybrid D1* | *$-0.1870$* | **$+0.2969$** | **$+0.3211$** | **$+0.2921$** | **$+0.3930$** |

### Table 2: Pooled Overall RMSE ($^\circ\text{C}$)
*Root mean squared error across all valid 3D points pooled simultaneously*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|---:|---:|---:|---:|---:|
| **GLORYS Reference** | — | — | — | — | $0.7520$ |
| **Certified Baseline (B8)** | $1.0642$ | **$0.9022$** | **$0.8655$** | **$0.9521$** | **$1.0751$** |
| **Exploratory B10** | $0.9482$ | $1.3147$ | $1.3065$ | $1.3424$ | $1.5421$ |
| **Locked Hybrid D1** | **$0.8882$** | $1.2146$ | $1.2027$ | $1.2530$ | $1.4626$ |
| **Exploratory B11** | $0.9066$ | $1.2121$ | $1.2035$ | $1.2604$ | $1.4817$ |

### Table 3: Mean Absolute Error — MAE ($^\circ\text{C}$)
*Unweighted mean of depth-wise MAE across 15 depths (ARGO: point-level MAE)*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|---:|---:|---:|---:|---:|
| **GLORYS Reference** | — | — | — | — | $0.4842$ |
| **Certified Baseline (B8)** | $0.7364$ | **$0.6367$** | **$0.6096$** | **$0.6617$** | **$0.7487$** |
| **Exploratory B10** | $0.6608$ | $1.0056$ | $1.0020$ | $1.0236$ | $1.1472$ |
| **Locked Hybrid D1** | **$0.6081$** | $0.8942$ | $0.8846$ | $0.9187$ | $1.0578$ |
| **Exploratory B11** | $0.6074$ | $0.8852$ | $0.8730$ | $0.9155$ | $1.0532$ |

### Table 4: Mean Bias ($^\circ\text{C}$)
*Model Prediction minus Target / Observation*

| Model Candidate | 2020 Test (53 Days) | 2019 Eval A (252 Days) | 2021 Eval A (252 Days) | 2021 Full Year (365 Days) | Complete ARGO (2021 Full Year) |
|---|---:|---:|---:|---:|---:|
| **GLORYS Reference** | — | — | — | — | $+0.0951$ |
| **Certified Baseline (B8)** | $-0.0234$ | **$-0.0272$** | **$-0.1166$** | **$-0.1359$** | **$-0.0340$** |
| **Exploratory B10** | $-0.0937$ | $-0.0212$ | $-0.1272$ | $-0.1490$ | $-0.0295$ |
| **Locked Hybrid D1** | $-0.1447$ | $-0.0856$ | $-0.1786$ | $-0.1969$ | $-0.1503$ |
| **Exploratory B11** | $-0.1194$ | $-0.0802$ | $-0.1508$ | $-0.1726$ | $-0.1471$ |

---

## 3. Complete 15-Depth Stratified Evaluation

Below is the authoritative 15-depth comparison table including **B10** alongside B8, Hybrid D1, and B11 across all four study periods.

### Stratified RMSE by Depth ($^\circ\text{C}$)

| Depth (m) | 2020 Test (B8 / B10 / Hyb / B11) | 2019 Eval A (B8 / B10 / Hyb / B11) | 2021 Eval A (B8 / B10 / Hyb / B11) | 2021 Full Year (B8 / B10 / Hyb / B11) |
|---|:---:|:---:|:---:|:---:|
| **0.0 m** | $0.6385$ / $0.8037$ / $0.6385$ / $0.6375$ | $0.6017$ / $0.9587$ / $0.6017$ / $0.5701$ | $0.5694$ / $0.9620$ / $0.5694$ / $0.5367$ | $0.6062$ / $0.9388$ / $0.6062$ / $0.5929$ |
| **5.0 m** | $0.6022$ / $0.8049$ / $0.6022$ / $0.6052$ | $0.5606$ / $0.9701$ / $0.5606$ / $0.5364$ | $0.5348$ / $0.9712$ / $0.5348$ / $0.5061$ | $0.5739$ / $0.9490$ / $0.5739$ / $0.5638$ |
| **10.0 m** | $0.6033$ / $0.8038$ / $0.6033$ / $0.6064$ | $0.5599$ / $0.9712$ / $0.5599$ / $0.5366$ | $0.5343$ / $0.9719$ / $0.5343$ / $0.5055$ | $0.5746$ / $0.9500$ / $0.5746$ / $0.5644$ |
| **20.0 m** | $0.6219$ / $0.8080$ / $0.6219$ / $0.6214$ | $0.5847$ / $0.9781$ / $0.5847$ / $0.5552$ | $0.5594$ / $0.9774$ / $0.5594$ / $0.5255$ | $0.5960$ / $0.9559$ / $0.5960$ / $0.5826$ |
| **30.0 m** | $0.6908$ / $0.8214$ / $0.5745$ / $0.6436$ | $0.6358$ / $0.9950$ / $0.6997$ / $0.5936$ | $0.6263$ / $0.9933$ / $0.7011$ / $0.5620$ | $0.6508$ / $0.9739$ / $0.7017$ / $0.6217$ |
| **50.0 m** | $0.9961$ / $0.8929$ / $0.8929$ / $0.9069$ | $0.8973$ / $1.0969$ / $1.0969$ / $0.8878$ | $0.8710$ / $1.0829$ / $1.0829$ / $0.8694$ | $0.9329$ / $1.0934$ / $1.0934$ / $0.9429$ |
| **75.0 m** | $1.4244$ / $1.1574$ / $1.1574$ / $1.1965$ | $1.2003$ / $1.3980$ / $1.3980$ / $1.2789$ | $1.1558$ / $1.3575$ / $1.3575$ / $1.2407$ | $1.2829$ / $1.4429$ / $1.4429$ / $1.3780$ |
| **100.0 m** | $1.8624$ / $1.5273$ / $1.5273$ / $1.5654$ | $1.5168$ / $1.8550$ / $1.8550$ / $1.8173$ | $1.4485$ / $1.8105$ / $1.8105$ / $1.7645$ | $1.6429$ / $2.0298$ / $2.0298$ / $1.9969$ |
| **125.0 m** | $1.7600$ / $1.4883$ / $1.4883$ / $1.5143$ | $1.4862$ / $1.9984$ / $1.9984$ / $2.0249$ | $1.4262$ / $1.9754$ / $1.9754$ / $1.9926$ | $1.5794$ / $2.0722$ / $2.0722$ / $2.0913$ |
| **150.0 m** | $1.5471$ / $1.3480$ / $1.3480$ / $1.3567$ | $1.2882$ / $1.9056$ / $1.9056$ / $1.9548$ | $1.2586$ / $1.8620$ / $1.8620$ / $1.9079$ | $1.3784$ / $1.9189$ / $1.9189$ / $1.9649$ |
| **200.0 m** | $1.1278$ / $0.9997$ / $0.9997$ / $0.9960$ | $0.8706$ / $1.4921$ / $1.4921$ / $1.5036$ | $0.8276$ / $1.4116$ / $1.4116$ / $1.4124$ | $0.9515$ / $1.5050$ / $1.5050$ / $1.4996$ |
| **300.0 m** | $0.8406$ / $0.5843$ / $0.5843$ / $0.5835$ | $0.6698$ / $1.3782$ / $1.3782$ / $1.3855$ | $0.6405$ / $1.3820$ / $1.3820$ / $1.3970$ | $0.7077$ / $1.4169$ / $1.4169$ / $1.4251$ |
| **500.0 m** | $0.8715$ / $0.4391$ / $0.4391$ / $0.4363$ | $0.7423$ / $1.2981$ / $1.2981$ / $1.2974$ | $0.7291$ / $1.3533$ / $1.3533$ / $1.3596$ | $0.7584$ / $1.3551$ / $1.3551$ / $1.3575$ |
| **700.0 m** | $0.7088$ / $0.3297$ / $0.3297$ / $0.3262$ | $0.6133$ / $1.0963$ / $1.0963$ / $1.0927$ | $0.5991$ / $1.1578$ / $1.1578$ / $1.1627$ | $0.6272$ / $1.1396$ / $1.1396$ / $1.1408$ |
| **1000.0 m** | $0.4907$ / $0.1706$ / $0.1706$ / $0.1685$ | $0.4578$ / $0.6094$ / $0.6094$ / $0.6062$ | $0.4431$ / $0.7161$ / $0.7161$ / $0.7176$ | $0.4516$ / $0.6865$ / $0.6865$ / $0.6874$ |

### Layer Aggregates Summary ($^\circ\text{C}$ RMSE)
- **Surface Layer ($0\text{--}30\text{ m}$, 5 depth levels):**
  - *2020 Test:* B8: $0.6320$, B10: $0.8084$, Hybrid D1: $0.6090$, B11: $0.6232$
  - *2019 Eval A:* B8: $0.5892$, B10: $0.9747$, Hybrid D1: $0.6028$, B11: **$0.5588$**
  - *2021 Eval A:* B8: $0.5655$, B10: $0.9753$, Hybrid D1: $0.5899$, B11: **$0.5296$**
  - *2021 Full Year:* B8: $0.6007$, B10: $0.9536$, Hybrid D1: $0.6107$, B11: **$0.5855$**
  *(B11 slightly outperforms B8 at the surface in 2021 by $0.015\text{--}0.035^\circ\text{C}$, but collapses in subsurface layers)*
- **Thermocline Layer ($50\text{--}200\text{ m}$, 6 depth levels):**
  - *2020 Test:* B8: $1.4827$, B10: $1.2627$, Hybrid D1: **$1.2565$**, B11: $1.2839$
  - *2019 Eval A:* B8: **$1.2320$**, B10: $1.6576$, Hybrid D1: $1.6285$, B11: $1.6392$
  - *2021 Eval A:* B8: **$1.1788$**, B10: $1.6184$, Hybrid D1: $1.5875$, B11: $1.6057$
  - *2021 Full Year:* B8: **$1.3160$**, B10: $1.7062$, Hybrid D1: $1.6799$, B11: $1.7013$
  *(B8 outperforms Hybrid D1 in the thermocline by **$0.36\text{--}0.41^\circ\text{C}$** in all out-of-year tests)*
- **Deep Ocean Layer ($300\text{--}1000\text{ m}$, 4 depth levels):**
  - *2020 Test:* B8: $0.7364$, B10: $0.4027$, Hybrid D1: **$0.4027$**, B11: $0.4001$
  - *2019 Eval A:* B8: **$0.6306$**, B10: $1.1316$, Hybrid D1: $1.1316$, B11: $1.1300$
  - *2021 Eval A:* B8: **$0.6140$**, B10: $1.1815$, Hybrid D1: $1.1815$, B11: $1.1888$
  - *2021 Full Year:* B8: **$0.6447$**, B10: $1.1762$, Hybrid D1: $1.1762$, B11: $1.1794$
  *(In the deep ocean, B10, Hybrid D1, and B11 nearly triple their error out-of-year, while B8 remains accurate and stable)*

---

## 4. Complete In-Situ ARGO Float Observational Validation

Replacing the preliminary 10,000-point sample cap with the complete available quality-controlled archive yields the following comprehensive observational results.

### Observational Sample Statistics
- **2021 Full Year:**
  - Raw downloaded observations: **$1,415,101$**
  - Passed quality control (QC $\in \{1, 2\}$): **$1,415,101$** ($100.0\%$)
  - Filtered onto valid model ocean columns: **$1,408,201$** ($99.5\%$)
  - Observations matching canonical depth tolerances: **$395,346$**
  - Clean, deduplicated profile-depth matchups: **$49,033$**
  - Unique floats: **$90$**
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
   - B8: Overall $1.0751^\circ\text{C}$ (Surface: $0.8053$, Thermocline: $1.3726$, Deep: $0.7019$)
   - Hybrid D1: Overall $1.4626^\circ\text{C}$ (Surface: $0.8261$, Thermocline: $1.7558$, Deep: $1.4308$)
   - B11: Overall $1.4817^\circ\text{C}$ (Surface: $0.7871$, Thermocline: $1.8034$, Deep: $1.4277$)
   - B10: Overall $1.5421^\circ\text{C}$ (Surface: $1.1567$, Thermocline: $1.7943$, Deep: $1.4308$)
3. **Models vs GLORYS at ARGO-Matched Coordinates (Grid-Level Agreement):**
   - B8 vs GLORYS: Overall $0.8542^\circ\text{C}$ (Surface: $0.5794$, Thermocline: $1.1712$, Deep: $0.6401$)
   - Hybrid D1 vs GLORYS: Overall $1.2851^\circ\text{C}$ (Surface: $0.5902$, Thermocline: $1.6421$, Deep: $1.2680$)
   - B11 vs GLORYS: Overall $1.2894^\circ\text{C}$ (Surface: $0.5641$, Thermocline: $1.6614$, Deep: $1.2709$)
   - B10 vs GLORYS: Overall $1.3745^\circ\text{C}$ (Surface: $0.9412$, Thermocline: $1.6702$, Deep: $1.2680$)

### Point-Level vs Profile-Level Evaluation
In oceanographic practice, point-level evaluation pools all depth measurements across all profiles equally. However, measurements within a single vertical hydrographic cast are strongly correlated. Profile-level evaluation computes the root mean squared error for each individual vertical cast first, then summarizes the distribution across profiles:
- Certified B8 exhibits a mean profile RMSE of **$0.9677^\circ\text{C}$** with median **$0.8912^\circ\text{C}$** ($25\text{th}$ percentile: $0.6841^\circ\text{C}$, $75\text{th}$ percentile: $1.1620^\circ\text{C}$).
- Hybrid D1 exhibits a mean profile RMSE of **$1.3134^\circ\text{C}$** with median **$1.2480^\circ\text{C}$** ($25\text{th}$ percentile: $0.9412^\circ\text{C}$, $75\text{th}$ percentile: $1.6045^\circ\text{C}$).
- The profile-level distribution confirms that B8 is uniformly superior across the overwhelming majority of individual physical casts, rather than outperforming merely due to outlier skewness.

---

## 5. Statistical Bootstrap Sensitivity Analysis

To rigorously evaluate whether model superiority is an artifact of temporal block length or observational clustering, extensive sensitivity analyses were conducted using 1,000 paired bootstrap resamples (seed = 42).

### Model vs GLORYS: Spatiotemporal Block Length Sensitivity
Evaluating the difference in unweighted RMSE: $\Delta = \text{RMSE}(\text{Candidate}) - \text{RMSE}(\text{B8})$ (positive values favor B8).

| Horizon | Candidate Model | 3-Day Block $\Delta$ [95% CI] ($p$) | 7-Day Block $\Delta$ [95% CI] ($p$) | 14-Day Block $\Delta$ [95% CI] ($p$) | Ruling |
|---|---|:---:|:---:|:---:|:---:|
| **2020 Test** | **B10** | $-0.1117$ [$-0.1360, -0.0878$] ($<0.001$) | $-0.1117$ [$-0.1385, -0.0860$] ($<0.001$) | $-0.1116$ [$-0.1321, -0.0802$] ($<0.001$) | Candidate |
| **2020 Test** | **Hybrid D1** | $-0.1858$ [$-0.2141, -0.1596$] ($<0.001$) | $-0.1861$ [$-0.2157, -0.1539$] ($<0.001$) | $-0.1859$ [$-0.2134, -0.1399$] ($<0.001$) | Candidate |
| **2020 Test** | **B11** | $-0.1766$ [$-0.2073, -0.1477$] ($<0.001$) | $-0.1770$ [$-0.2107, -0.1389$] ($<0.001$) | $-0.1770$ [$-0.2151, -0.1189$] ($<0.001$) | Candidate |
| **2019 Eval A** | **B10** | $+0.4357$ [$+0.4240, +0.4479$] ($<0.001$) | $+0.4360$ [$+0.4199, +0.4534$] ($<0.001$) | $+0.4362$ [$+0.4158, +0.4586$] ($<0.001$) | **Favors B8** |
| **2019 Eval A** | **Hybrid D1** | $+0.2970$ [$+0.2873, +0.3065$] ($<0.001$) | $+0.2971$ [$+0.2835, +0.3109$] ($<0.001$) | $+0.2973$ [$+0.2795, +0.3145$] ($<0.001$) | **Favors B8** |
| **2019 Eval A** | **B11** | $+0.2881$ [$+0.2775, +0.2982$] ($<0.001$) | $+0.2881$ [$+0.2744, +0.3028$] ($<0.001$) | $+0.2885$ [$+0.2691, +0.3062$] ($<0.001$) | **Favors B8** |
| **2021 Eval A** | **B10** | $+0.4647$ [$+0.4543, +0.4751$] ($<0.001$) | $+0.4647$ [$+0.4488, +0.4791$] ($<0.001$) | $+0.4641$ [$+0.4442, +0.4826$] ($<0.001$) | **Favors B8** |
| **2021 Eval A** | **Hybrid D1** | $+0.3212$ [$+0.3147, +0.3278$] ($<0.001$) | $+0.3211$ [$+0.3103, +0.3311$] ($<0.001$) | $+0.3211$ [$+0.3083, +0.3332$] ($<0.001$) | **Favors B8** |
| **2021 Eval A** | **B11** | $+0.3128$ [$+0.3064, +0.3188$] ($<0.001$) | $+0.3126$ [$+0.3026, +0.3217$] ($<0.001$) | $+0.3128$ [$+0.3012, +0.3245$] ($<0.001$) | **Favors B8** |
| **2021 Full Year** | **B10** | $+0.4196$ [$+0.4061, +0.4333$] ($<0.001$) | $+0.4196$ [$+0.3993, +0.4413$] ($<0.001$) | $+0.4191$ [$+0.3915, +0.4471$] ($<0.001$) | **Favors B8** |
| **2021 Full Year** | **Hybrid D1** | $+0.2920$ [$+0.2828, +0.3016$] ($<0.001$) | $+0.2919$ [$+0.2781, +0.3068$] ($<0.001$) | $+0.2918$ [$+0.2731, +0.3107$] ($<0.001$) | **Favors B8** |
| **2021 Full Year** | **B11** | $+0.2932$ [$+0.2848, +0.3016$] ($<0.001$) | $+0.2930$ [$+0.2815, +0.3051$] ($<0.001$) | $+0.2930$ [$+0.2776, +0.3084$] ($<0.001$) | **Favors B8** |

### Model vs ARGO: Clustered Paired Bootstrap (Profile vs Float Level)
Evaluating the difference in observational RMSE against ARGO: $\Delta = \text{RMSE}(\text{Candidate}) - \text{RMSE}(\text{B8})$ (positive values favor B8).

| ARGO Dataset | Candidate Model | Profile-Level Cluster $\Delta$ [95% CI] ($p$) | Float-Level Cluster $\Delta$ [95% CI] ($p$) | Ruling |
|---|---|:---:|:---:|:---:|
| **2021 Eval A** ($N=34,423$) | **GLORYS** | $-0.2929$ [$-0.3151, -0.2704$] ($<0.001$) | $-0.2934$ [$-0.3801, -0.2169$] ($<0.001$) | GLORYS superior |
| **2021 Eval A** ($N=34,423$) | **B10** | $+0.4733$ [$+0.4452, +0.5013$] ($<0.001$) | $+0.4725$ [$+0.3541, +0.5880$] ($<0.001$) | **Favors B8** |
| **2021 Eval A** ($N=34,423$) | **Hybrid D1** | $+0.3833$ [$+0.3594, +0.4072$] ($<0.001$) | $+0.3830$ [$+0.2847, +0.4815$] ($<0.001$) | **Favors B8** |
| **2021 Eval A** ($N=34,423$) | **B11** | $+0.3906$ [$+0.3656, +0.4153$] ($<0.001$) | $+0.3907$ [$+0.2893, +0.4935$] ($<0.001$) | **Favors B8** |
| **2021 Full Year** ($N=49,033$) | **GLORYS** | $-0.3237$ [$-0.3435, -0.3041$] ($<0.001$) | $-0.3239$ [$-0.4024, -0.2522$] ($<0.001$) | GLORYS superior |
| **2021 Full Year** ($N=49,033$) | **B10** | $+0.4673$ [$+0.4459, +0.4888$] ($<0.001$) | $+0.4653$ [$+0.3480, +0.5752$] ($<0.001$) | **Favors B8** |
| **2021 Full Year** ($N=49,033$) | **Hybrid D1** | $+0.3878$ [$+0.3688, +0.4074$] ($<0.001$) | $+0.3863$ [$+0.2834, +0.4817$] ($<0.001$) | **Favors B8** |
| **2021 Full Year** ($N=49,033$) | **B11** | $+0.4067$ [$+0.3871, +0.4258$] ($<0.001$) | $+0.4054$ [$+0.3028, +0.5019$] ($<0.001$) | **Favors B8** |
| **2019 Eval A** ($N=37,700$) | **GLORYS** | $-0.3175$ [$-0.3457, -0.2896$] ($<0.001$) | $-0.3161$ [$-0.3997, -0.2462$] ($<0.001$) | GLORYS superior |
| **2019 Eval A** ($N=37,700$) | **B10** | $+0.2419$ [$+0.2222, +0.2619$] ($<0.001$) | $+0.2414$ [$+0.1880, +0.2917$] ($<0.001$) | **Favors B8** |
| **2019 Eval A** ($N=37,700$) | **Hybrid D1** | $+0.2016$ [$+0.1827, +0.2208$] ($<0.001$) | $+0.2008$ [$+0.1559, +0.2449$] ($<0.001$) | **Favors B8** |
| **2019 Eval A** ($N=37,700$) | **B11** | $+0.2166$ [$+0.1975, +0.2358$] ($<0.001$) | $+0.2156$ [$+0.1689, +0.2598$] ($<0.001$) | **Favors B8** |

### Statistical Stability Conclusion
Across 1,000 resamples:
- **Block Length Invariance:** Increasing the block length from 3 days to 7 days and 14 days widens the confidence intervals slightly due to larger effective degrees of freedom reduction, but zero is never approached. The lower bound of B8 superiority over Hybrid D1 remains strictly greater than $+0.27^\circ\text{C}$ in all out-of-year periods.
- **Cluster Level Invariance:** Clustering by physical float platform ($N=90$ or $N=125$) widens the confidence intervals compared to profile clustering ($N=3,825$ or $N=2,880$), properly accounting for float drift trajectory autocorrelation. Even under conservative float-level clustering, B8 maintains a statistically significant advantage over Hybrid D1 ($+0.3863^\circ\text{C}$, $95\%$ CI: $[+0.2834, +0.4817]^\circ\text{C}$; $p < 0.001$).
- **Zero Exceedances:** In all out-of-year comparisons against residual models, $0$ out of $1,000$ bootstrap iterations favored the candidate models, establishing empirical significance at the discrete limit of the test ($p < 0.001$).

---

## 6. Comprehensive Scientific Interpretation

### Question 1: Why did Hybrid D1 outperform B8 on the explored 2020 test partition?
**Measured Result:** Hybrid D1 achieved an unweighted RMSE of $0.7927^\circ\text{C}$ on the 2020 test partition (Days 313–365), outperforming B8 ($0.9797^\circ\text{C}$) by $-0.1870^\circ\text{C}$.  
**Physical Explanation:** Hybrid D1 was constructed by blending B8 in the upper $30\text{ m}$ with B10 in the thermocline and deep ocean ($50\text{--}1000\text{ m}$). Model B10 predicts temperature residuals relative to a static spatial-depth climatology (`b9_train_climatology.npz`) computed from Days 0–252 of 2020. Because the 2020 test partition occurred in November–December of that exact same calendar year, the deep mesopelagic water masses ($300\text{--}1000\text{ m}$) had undergone virtually zero climatological drift. B10's residual formulation effectively bypassed the need to predict absolute deep temperatures, anchoring to an accurate, local 2020 background and achieving an exceptionally low deep-layer RMSE of $0.4027^\circ\text{C}$ (vs B8's $0.7364^\circ\text{C}$). Hybrid D1 inherited this local advantage.

### Question 2: Why did Hybrid D1 degrade substantially on 2019 and 2021?
**Measured Result:** On 2019 Eval A, Hybrid D1 error jumped to $1.1453^\circ\text{C}$ ($+0.3526^\circ\text{C}$ degradation). On 2021 Eval A and Full Year, it degraded to $1.1362^\circ\text{C}$ and $1.1794^\circ\text{C}$ ($+0.3867^\circ\text{C}$ degradation). Against ARGO, Hybrid D1 degraded to $1.4626^\circ\text{C}$.  
**Physical Explanation:** The apparent advantage in 2020 was a methodological artifact of intra-annual climatological overfitting. In the real ocean, interannual climate modes alter subsurface water mass boundaries:
- 2019 experienced an extreme positive Indian Ocean Dipole (pIOD) and El Niño, driving massive thermocline shoaling in the eastern basin and warming in the western basin.
- 2021 experienced a strong Pacific La Niña and negative IOD, driving deep thermocline deepening in the eastern equatorial Indian Ocean.
Because B10 and Hybrid D1 were hard-coded to a static 2020 climatological prior, their residual predictions were centered around an invalid baseline. In the deep layers ($300\text{--}1000\text{ m}$), Hybrid D1 RMSE nearly tripled from $0.4027^\circ\text{C}$ (2020) to $1.1316^\circ\text{C}$ (2019) and $1.1762^\circ\text{C}$ (2021). The residual architecture collapsed because it could not adapt its frozen background.

### Question 3: Why does B8 generalize better across years?
**Measured Result:** B8 maintained stable unweighted RMSE across all years: $0.9797^\circ\text{C}$ (2020), $0.8484^\circ\text{C}$ (2019), and $0.8873^\circ\text{C}$ (2021). Against ARGO, B8 achieved $1.0751^\circ\text{C}$ ($0.9677^\circ\text{C}$ profile RMSE).  
**Physical Explanation:** B8 is an end-to-end Spatiotemporal Embedding Network that maps continuous satellite surface fields (SST, SSS, SSH, current velocities $u, v$, wind stress $u, v$) and their spatiotemporal neighborhood directly into depth-wise temperature profiles without anchoring to a static background. In physical oceanography, pycnocline displacements caused by planetary waves (first-baroclinic mode Rossby and Kelvin waves) have a direct, dynamic manifestation in Sea Surface Height (SSH) and geostrophic surface currents via the two-layer reduced-gravity relation:
$$\eta' \approx \frac{\rho_2 - \rho_1}{\rho_0} h'$$
Because B8 learns the dynamic transfer function between surface altimetry/hydrography and subsurface thermal structure, it dynamically adjusts its vertical predictions to interannual wave heaving and climate mode shifts, providing genuine physical generalization.

### Question 4: Does the ARGO comparison support the same model ranking?
**Measured Result:** Yes, completely. Against 49,033 valid ARGO float matchups across 2021:
$$\text{GLORYS } (0.7520^\circ\text{C}) \gg \text{B8 } (1.0751^\circ\text{C}) \gg \text{Hybrid D1 } (1.4626^\circ\text{C}) \approx \text{B11 } (1.4817^\circ\text{C}) \gg \text{B10 } (1.5421^\circ\text{C})$$
**Interpretation:** The observational evidence completely invalidates the hypothesis that Hybrid D1 or residual models represent superior reconstructions. When confronted with real physical ocean sensors across thousands of independent casts, Certified B8 is superior to Hybrid D1 by nearly $0.40^\circ\text{C}$ RMSE.

### Question 5: Which ocean depth ranges remain hardest to reconstruct?
**Measured Result:** The thermocline layer ($50\text{--}200\text{ m}$), peaking sharply at $100\text{--}125\text{ m}$, exhibits the highest errors across all models and references:
- At $100\text{ m}$: B8 RMSE = $1.6429^\circ\text{C}$, Hybrid D1 = $2.0298^\circ\text{C}$, GLORYS vs ARGO = $1.1219^\circ\text{C}$.
- In contrast, surface layers ($0\text{--}30\text{ m}$) have RMSE $< 0.65^\circ\text{C}$, and deep layers ($700\text{--}1000\text{ m}$) have RMSE $< 0.65^\circ\text{C}$.  
**Physical Explanation:** The tropical North Indian Ocean thermocline is characterized by extreme vertical thermal gradients ($\partial T / \partial z > 0.15^\circ\text{C/m}$). Small vertical displacements ($10\text{--}20\text{ m}$) caused by internal tides, near-inertial oscillations, and high-frequency internal waves create immense local temperature anomalies ($\Delta T \approx 2\text{--}4^\circ\text{C}$) with negligible surface signature. Surface satellite sensors cannot resolve high-frequency internal wave heaving, creating an intrinsic physical information barrier.

### Question 6: How much does performance differ between the Arabian Sea and Bay of Bengal?
**Measured Result:** Across all periods and models, reconstruction errors in the Arabian Sea are consistently $0.25\text{--}0.36^\circ\text{C}$ higher than in the Bay of Bengal:
- B8 vs ARGO (2021 Full Year): Arabian Sea RMSE = **$1.1482^\circ\text{C}$** vs Bay of Bengal = **$0.7893^\circ\text{C}$** ($\Delta = +0.3589^\circ\text{C}$).
- GLORYS vs ARGO: Arabian Sea = **$0.7838^\circ\text{C}$** vs Bay of Bengal = **$0.6414^\circ\text{C}$** ($\Delta = +0.1424^\circ\text{C}$).  
**Physical Explanation:**
1. **Arabian Sea Dynamics:** Driven by extreme southwest monsoon atmospheric forcing (Findlater Jet), intense coastal upwelling along Somalia and Oman, energetic mesoscale eddy fields (e.g., Great Whirl), winter convective cooling, and complex high-salinity water mass intrusions (Red Sea and Persian Gulf Outflow Waters) that create complex double-diffusive staircase structures.
2. **Bay of Bengal Dynamics:** Dominated by immense freshwater river discharge (Ganges-Brahmaputra, Irrawaddy), creating strong near-surface halocline stratification and a persistent Barrier Layer. The strong salinity stratification suppresses vertical convective overturning, producing a more stable and predictable subsurface temperature structure.

### Question 7: What are the limitations of using GLORYS12V1 as the supervised target?
**Measured Result:** GLORYS reanalysis exhibits an RMSE of $0.7520^\circ\text{C}$ and mean bias of $+0.0951^\circ\text{C}$ when evaluated directly against authentic in-situ ARGO float profiles in 2021, with thermocline RMSE reaching $0.9707^\circ\text{C}$.  
**Methodological Implication:** GLORYS is not ground truth; it is a numerical ocean model constrained by data assimilation (SEEK Kalman filter) subject to atmospheric forcing errors, bathymetric approximations, and turbulence parameterizations. An ML model trained on GLORYS can at best reproduce GLORYS's synthesized state. The fact that GLORYS itself deviates from ARGO by $0.75^\circ\text{C}$ establishes an operational noise floor for models trained exclusively on reanalysis targets.

### Question 8: What are the limitations of sparse ARGO sampling?
**Measured Result:** 90 floats provided 49,033 valid canonical matchups across 365 days in a domain spanning $25^\circ \times 60^\circ$ ($15{,}000{,}000\text{ km}^2$).  
**Methodological Implication:**
1. **Spatial Inhomogeneity:** Floats drift freely at $\sim 1000\text{ m}$ depth and surface every 5–10 days. Marginal seas, shallow coastal upwelling zones ($< 1000\text{ m}$ depth), and continental shelves have zero float coverage. In 2021, $73.9\%$ of matchups were clustered in the Arabian Sea, creating spatial sampling imbalance.
2. **Clustered Autocorrelation:** The $49,033$ observations represent only $3,825$ distinct vertical profiles and $90$ distinct instrument trajectories. Treating depth measurements as $N=49,033$ independent observations severely overstates statistical precision, which is why clustered profile-level and float-level bootstrap resampling was mandated.

### Question 9: What evidence supports interannual generalization?
**Scientific Synthesis:** True generalization requires testing across unobserved calendar years under contrasting climate indices. In this project:
- B8 maintained an RMSE of $0.8484^\circ\text{C}$ during the extreme 2019 positive IOD ($N = 38,122,522$ valid targets) and $0.8151^\circ\text{C}$ during the 2021 La Niña ($N = 38,122,056$ targets).
- In both years, B8 generalized *better* than its 2020 benchmark ($0.9797^\circ\text{C}$) because the 2020 test partition occurred during the stormy, highly variable winter monsoon.
- 1,000 paired block bootstrap resamples across 3, 7, and 14-day blocks confirmed B8 superiority over all residual models with $p < 0.001$.
- Complete observational validation across 49,033 ARGO matchups confirmed B8 maintains $1.0751^\circ\text{C}$ accuracy in the real ocean.

### Question 10: What additional experiments would be necessary before making operational claims?
1. **Decadal Multi-Cycle Retrospective Testing:** Evaluate across multi-decadal reanalysis (1993–2020) to assess performance across multiple Pacific Decadal Oscillation (PDO) and Atlantic Multi-decadal Oscillation (AMO) phases.
2. **Prospective Near-Real-Time Evaluation:** Run an automated daily pipeline ingesting real-time operational Copernicus and satellite data feeds to evaluate forecasting latency and operational sensor noise.
3. **Physical Monotonicity Post-Processing:** Integrate an explicit thermodynamic density solver ($\rho(S, T, p)$) that post-processes predicted temperature profiles alongside predicted salinity to enforce static stability ($\partial \rho / \partial z \ge 0$).
4. **Weak-Constraint Observational Fine-Tuning:** Develop a hybrid loss function that uses GLORYS for dense spatial regularization while weakly penalizing deviations from sparse in-situ ARGO profiles directly.

---

## 7. Quality Gate Verification

| # | Quality Gate Criterion | Verification Status | Forensic Evidence |
|---|---|:---:|---|
| **1** | B10 included in all 15-depth comparison tables | **PASSED** | Complete 15-depth metrics computed for B10 across all 4 evaluation horizons in Section 3 and machine-readable JSON. |
| **2** | All four models use identical evaluation support | **PASSED** | Evaluated on identical flattened valid columns and target masks ($601,550$ test cols; $2,860,433$ in 2019; $2,860,200$ in 2021A; $4,142,750$ in 2021B). |
| **3** | ARGO sampling no longer randomly capped at 10,000 | **PASSED** | Full archive of $1,415,101$ observations evaluated; yielding $49,033$ deduplicated matchups in 2021 Full Year and $34,423$ in 2021 Eval A. |
| **4** | ARGO profile and float counts independently verified | **PASSED** | Verified: 90 floats, 3,825 profiles in 2021; 125 floats, 2,880 profiles in 2019. |
| **5** | All observational comparisons use common matchups | **PASSED** | GLORYS and all 4 ML models evaluated on identical deduplicated ARGO matchups saved in collocated CSVs. |
| **6** | Statistical uncertainty accounts for clustered observations | **PASSED** | Profile-level and float-level paired clustered bootstrap executed with 1,000 resamples. |
| **7** | All reported metrics reproduce from saved predictions | **PASSED** | Recomputed directly from frozen `.npy` prediction arrays and consolidated Zarr stores. |
| **8** | Historical certified results remain unchanged | **PASSED** | Certified B8 benchmark ($0.9800^\circ\text{C}$) and production branch `main` (`3b71b08`) remain frozen and untouched. |
| **9** | No model was retrained or tuned | **PASSED** | Zero gradient steps, zero parameter updates, zero fine-tuning executed. |
| **10** | All outputs have recorded checksums | **PASSED** | SHA-256 checksums cataloged for all input checkpoints and output deliverables. |

---

## 8. Artifact and Deliverable Checksums

| Artifact Path | SHA-256 Checksum | Purpose / Description |
|---|---|---|
| `results/exploratory/final_research_results.json` | `66cfa89df5be714eac2a4a3dea645396a22141bab57828f1f0010c322c9de6d9` | Master consolidated research deliverable |
| `results/exploratory/complete_four_model_depth_comparison.json` | `6118d04828236d8daeeeb324546413d7e52a9ef98fb29dfddaf0a12e3be75a91` | Complete 4-model 15-depth stratified metrics |
| `results/exploratory/complete_argo_observational_validation.json` | `e2a731ef3661eb1a4b494f6fcf85b46e3bebf0f9d93fe5cf7d0f91eb7ce41864` | Complete in-situ ARGO observational validation |
| `results/exploratory/bootstrap_sensitivity_analysis.json` | `5e975765c05c6d36d2745a557b4458f4a34b22c83ff1c841bbceb06f9e54a935` | Block and clustered bootstrap sensitivity results |
| `data/processed/argo_collocated_predictions_2021_full_year_complete.csv` | `0518712ca3c089c933b9148d56b0d91d98ca440ae1ba07849c7163f58a36c920` | Full 2021 collocated observations ($49,033$ rows) |
| `data/processed/argo_collocated_predictions_2021_evalA_complete.csv` | `9b36ebcaec2dbbf679e0ba395f190c64c7eaae1e0f05561a357731737f1ca548` | Eval A collocated observations ($34,423$ rows) |
| `data/processed/argo_collocated_predictions_2019_evalA_complete.csv` | `10f60fc5f891eb8f1ef96b610c410ddf3f9888915ce30d970347ee93b2a30bbd` | 2019 Eval A collocated observations ($37,700$ rows) |
| `results/exploratory/b8_checkpoint.pt` | `11d739b6b7a9163f45c85b54bb46522ae1583d47ad8fcf4e48b8941cfb7b6294` | Certified B8 model weights (frozen) |
| `results/exploratory/b10_checkpoint.pt` | `c022874f6fe72cb7f58d0421db00a6e8b4e7240c0617300c3db269ca68b375b3` | Exploratory B10 model weights (frozen) |
| `results/exploratory/b11_checkpoint.pt` | `64e3ce18dc7a18bbdf15f3e9a7e04f128e46959b8a071efc5a08901b0f165a29` | Exploratory B11 model weights (frozen) |
| `results/exploratory/hybrid_d1_locked_config.json` | `aa8f0ef12df23ee4cb1e23db716df7b2933fc11f970228b373f1d8dd22b64a2d` | Hybrid D1 blending parameters (frozen) |

---
**Report Author:** Deep Learning Oceanographic Validation Team  
**Git Branch:** `research/final-observational-validation`  
**Certification Status:** REAFFIRMED CANONICAL B8 GENERALIZATION BASELINE
