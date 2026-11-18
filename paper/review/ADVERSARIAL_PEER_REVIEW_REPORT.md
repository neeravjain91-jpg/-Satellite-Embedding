# Adversarial Pre-Submission Peer Review Report

**Manuscript Title:** *Satellite Embedding-Based Deep Learning for Depth-Wise Subsurface Ocean Temperature Reconstruction in the North Indian Ocean*  
**Repository:** `C:\Users\ASUS\Downloads\code`  
**Audited Branch & Commit:** `paper/ieee-manuscript` @ `082c3cef238fdde0c878b67aa44254bb172108c9`  
**Review Branch:** `paper/adversarial-review` (Strictly read-only audit; zero files in `paper/ieee/` modified)  
**Target Venues Considered:** *IEEE Transactions on Geoscience and Remote Sensing (TGRS)*, *Remote Sensing of Environment (RSE)*, *Journal of Geophysical Research: Oceans*  
**Companion Audit Artifacts:**
- [`NUMERICAL_INDEPENDENT_VERIFICATION.json`](NUMERICAL_INDEPENDENT_VERIFICATION.json)
- [`REFERENCE_VERIFICATION.json`](REFERENCE_VERIFICATION.json)
- [`FIGURE_TABLE_AUDIT.json`](FIGURE_TABLE_AUDIT.json)
- [`SCIENTIFIC_CLAIM_AUDIT.json`](SCIENTIFIC_CLAIM_AUDIT.json)
- [`SUBMISSION_READINESS_SCORECARD.md`](SUBMISSION_READINESS_SCORECARD.md)

---

## FINAL EDITORIAL DECISION: **`REJECT`** (In Current Form)

**Decisive Grounds for Rejection:**  
An independent forensic forward-pass audit of the frozen checkpoints and preprocessing scripts uncovered a **catastrophic, previously undetected two-line coordinate-hashing and serialization bug** (`CRIT-01`) in `models/baselines.py` (lines 221, 238–239) and `scripts/train_b9_residual.py` (lines 98–104). That bug silently corrupted **100% of fractional-latitude ocean cells (8,950 / 12,038 cells = 74.35% of the North Indian Ocean grid)** in `results/exploratory/b9_train_climatology.npz` by replacing local spatial means with the spatially flat domain-mean profile `global_depth_clim` (up to `6.3163 °C` error). Because 2020 Test inference used `B1_Climatology.predict()` (self-consistent buggy keys -> uncorrupted local means) while 2019/2021 out-of-year and ARGO inference loaded `b9_train_climatology.npz` (74.35% corrupted), **the manuscript's entire central scientific claim—the "in-year versus out-of-year generalization reversal" and "deep-ocean collapse of reference-anchored models"—is a pure software artifact**.

Counterfactual evaluation of the **exact same frozen checkpoints** (zero retraining) with the uncorrupted 2020 Days 0–252 spatial mean—independently corroborated by stratifying the *existing* frozen `.npy` files into uncorrupted integer latitudes (`25.65%`) versus corrupted fractional latitudes (`74.35%`)—proves that **Hybrid D1 and B11 outperform B8 across every single GLORYS12V1 and independent ARGO horizon** (e.g., 2021 Full Year: Hybrid D1 `0.8501 °C` vs. B8 `0.8873 °C`; 2021 ARGO: Hybrid D1 `0.9801 °C` vs. B8 `1.0751 °C`; deep-ocean RMSE remains `0.4089–0.4679 °C` rather than tripling to `1.13–1.19 °C`).

In addition to `CRIT-01`, the manuscript suffers from **two further independent critical defects**:
1. **`CRIT-02` (Bibliographic Integrity Failure):** Live Crossref/DataCite/DOI verification of all 30 references revealed a **completely wrong/fabricated author list** on `meng2023pgan` (5 wrong authors vs. 6 official Crossref authors), **two non-existent HTTP 404 DOIs** (`su2018jgr` `10.1002/2017JC013491` and `mears2022ccmp_product` `10.5067/CCMP3-6H431`, the latter also printed in Table I), and erroneous author given names in four additional peer-reviewed citations (`han2019cnn`, `su2015indian`, `su2021lstm`, `taburet2019duacs`).
2. **`CRIT-03` (Oceanographic Physical Validity Failure in ARGO Validation):** Argo in-situ temperature (`temp`, $T$) is compared directly against GLORYS12V1 potential temperature (`thetao`, $\theta$) without TEOS-10 conversion (creating a `+0.1069 °C` adiabatic bias at 1,000 m that explains **72%** of GLORYS12V1's apparent `-0.1480 °C` deep cold bias), Argo pressure (`pres`, dbar) is silently renamed to geometric depth (`depth`, m) (`+8.20 m` offset at 1,000 dbar), and the manuscript fails to disclose that GLORYS12V1 **directly assimilates Argo profiles** (making Comparison A an in-sample assimilation residual, not an independent observational test).

Nine `MAJOR` and five `MINOR` issues further bar submission in current form, including four direct internal numerical contradictions (`520` vs. `456` ARGO `0 m` matchups; `main.tex` vs. Table II Train/Val target counts; `1.4309` vs. `1.4476 °C` at 300 m; Table IV float32 drift), three mutually contradictory sub-basin definitions, three inconsistent figure-numbering schemes across `manuscript.pdf`, `manuscript.docx`, and `SOURCE_TRACEABILITY.md`, cherry-picking of a `CRIT-01`-corrupted profile in Fig. 9(c), severe under-training (4 epochs on 7% of 1 year, single seed, asymmetric `val_data` handling in B8), and statistical defects (4-block 14-day degeneracy, 1-day tail blocks, 60 uncorrected multiple tests).

---

## 1. Three Independent Reviewer Perspectives

### Reviewer 1 — Physical Oceanography & Subsurface Ocean Dynamics
> **Recommendation: `REJECT`**  
> From a physical oceanography standpoint, two findings make the manuscript unpublishable as written. First, the purported tripling of deep-ocean (300–1,000 m) temperature error from `0.40 °C` to `1.13–1.19 °C` between 2020 and 2019/2021—attributed in Section VIII-A to the 2019 positive Indian Ocean Dipole (IOD) and 2021 La Niña—is physically implausible at 500–1,000 m over a single year, where interannual basin-average isotherm excursions are typically a few tenths of a degree, not >1 °C across the full North Indian Ocean. The forensic code audit explains why: `b9_train_climatology.npz` overwrote 74.35% of the grid with a single domain-mean vertical profile, erasing the ~2–4 °C east–west intermediate-water thermal contrast between the warm, saline Red Sea/Persian Gulf outflow in the Arabian Sea and cooler Bay of Bengal waters! Once fixed, deep-ocean error is `0.41–0.47 °C` across all years, matching physical expectations.  
> Second, the ARGO validation commits textbook observational oceanography errors: comparing in-situ temperature ($T$) directly against potential temperature ($\theta$) without TEOS-10 conversion, silently renaming pressure (`dbar`) to geometric depth (`m`), and juxtaposing GLORYS12V1-vs.-Argo (`0.7520 °C`) with B8-vs.-Argo (`1.0751 °C`) without disclosing that GLORYS12V1 actively assimilates the very Argo profiles being evaluated. Additionally, a `0.75° × 0.75°` spatial patch (~80 km) and a 5-day temporal window cannot resolve North Indian Ocean mesoscale eddies (100–250 km radius) or baroclinic Rossby/Kelvin propagation timescales (weeks to months). Finally, Table VI and Section VII-C misreport their own sub-basin geographic boundaries (`77.5°E` claimed vs. `45–77°E` / `80–100°E` computed).

### Reviewer 2 — Spatiotemporal Deep Learning & Geophysical ML
> **Recommendation: `REJECT`**  
> Beyond the pipeline-breaking `CRIT-01` serialization bug, the machine learning contribution and experimental protocol fall well short of *IEEE TGRS* / *RSE* standards. Calling a 2-layer supervised Conv2D (`3×3`) + 2-layer GRU (`T=5`) + 2-layer MLP a "satellite embedding-based deep learning framework" misuses modern representation-learning terminology: the 128-D hidden vector $\mathbf{z}_i$ is never self-supervised, contrastively trained, analyzed, or transferred to downstream tasks. Technically, the comparison among B8, B10, and B11 is confounded by an undocumented training asymmetry: `B8_EmbeddingModel.fit()` accepts `val_data` and completely ignores it (fixed 4 epochs, unpinned PyTorch/DataLoader RNG causing `±0.097 °C` single-depth run-to-run variance), whereas B10 and B11 perform deterministic best-validation checkpoint restoration. Training every model for just 4 epochs (~780 Adam updates) on a single 7% random subsample (`200,000` of `2.87M` columns) from 253 days of a single year, with no learning-rate schedule, no convergence diagnostics, no multi-seed uncertainty, no land-mask indicator channel (filling coastal land NaNs with standardized mean `0.0`), and no comparison against modern 2022–2025 spatiotemporal architectures (ConvLSTM/DORS, Vision/Swin-Transformer hybrids, U-Net/3D-CNN) or observation-based benchmarks (ARMOR3D, EN4) is insufficient for top-tier publication.

### Reviewer 3 — Experimental Design, Observational Validation & Statistical Inference
> **Recommendation: `REJECT`**  
> Although the authors deserve credit for attempting autocorrelation-aware block/clustered bootstrapping and live ERDDAP QC verification, four statistical and forensic flaws invalidate the reported inference. First, `CRIT-01` invalidates every out-of-year and ARGO hypothesis test in Tables IX and X. Second, reporting `p_two = 0.001998` from `B = 1,000` replicates on a **4-block** 14-day partition of the 53-day 2020 Test set (`35` unordered multisets; minimum sign-test resolution `2/2^4 = 0.125`) misrepresents discrete resampling resolution; similarly, non-overlapping blocking on 365 days assigns a single 1-day tail block (Dec 31) the same resampling weight as 14-day blocks, and citing Phipson & Smyth (2010) (exact Monte Carlo permutation p-values) for percentile bootstrap sign counts conflates permutation and bootstrap theory. Third, 60 simultaneous tests are reported across Tables IX and X with zero multiple-comparison control and zero accounting for spatial correlation across daily GLORYS fields. Fourth, iterative model development (`B8 -> B9 -> B10 -> Hybrid D1 -> B11`) repeatedly inspected 2020 Test RMSE across every stage, and `main.tex` contains multiple unforced internal numerical contradictions (`520` vs. `456` ARGO `0 m` rows; Train/Val 3D target counts contradicting Table II; `1.4309` vs. `1.4476 °C` at 300 m; an impossible `<=77.5°E` / `>77.5°E` sum leaving `922` unmatched points).

---

## 2. Ten-Domain Forensic Audit Summary

| Domain | Scope Audited | Key Forensic Verification Result |
| :--- | :--- | :--- |
| **Review 1** | Scientific Contribution & Novelty | Standard supervised Conv2D(`3×3`)–GRU(`T=5`)–MLP misbranded as "satellite embedding"; missing 2022–2025 ConvLSTM/Transformer/ARMOR3D/EN4 literature and baselines (`MAJ-01`). |
| **Review 2** | Dataset & Preprocessing Integrity | Uncovered `CRIT-01` (`models/baselines.py` + `train_b9_residual.py`). Also verified 4-way masking, `0.5` bilinear footprint threshold (`regrid.py`), `0.494 m -> 0 m` extension (`depth_interpolation.py`), purge clamping (`spatial_temporal_context.py`), non-conservative downsampling aliasing, and land-to-`0.0` filling without mask channel (`MAJ-08`). |
| **Review 3** | Model Identity & Reproducibility | Independent PyTorch forward pass verified `b8_checkpoint.pt` matches saved `.npy` arrays to `≤ 1.14e-5 °C` across all 4 horizons (`OBS-01`), and `b11_checkpoint.pt` has `0.0` weight diff vs. `b11_exp_c1_checkpoint.pt` (`MIN-01`). **HOWEVER**, `b10_checkpoint.pt` and `b11_checkpoint.pt` paired with `b9_train_climatology.npz` match 2019/2021 to `≤ 3.8e-6 °C` while diverging from 2020 Test by `3.538 °C` on valid cells — directly exposing `CRIT-01`! |
| **Review 4** | Independent Full-Precision Numerical Reproduction | Recomputed all 4 models × 4 horizons × 15 depths + layers + basins directly from raw Zarr stores and `.npy` arrays in `float64`. Confirmed saved `.npy` arrays match Tables IV–V to `≤ 0.0001 °C` (`OBS-01`), caught 4 concrete internal contradictions (`MAJ-02`), exact 12-decimal `0.887349749325` rounding proximity (`MIN-02`), and proved `CRIT-01` overturns every out-of-year and ARGO comparison. |
| **Review 5** | Figure & Table Forensics | Caught 3 mutually inconsistent figure-numbering systems across `manuscript.pdf`, `manuscript.docx`, and `SOURCE_TRACEABILITY.md` (`MAJ-06`); Table VI headers lying about basin bounds (`MAJ-03`); Fig. 9(a,b) & Fig. 10(b) plotting `77.5°E` while captions cite `45–77°E` counts (`MAJ-03`, `MAJ-06`); Fig. 9(c) omitting `0.0 m` without disclosure and cherry-picking a `CRIT-01`-corrupted profile (`12.862°N -> 12.75°N`) via `|b8 - 0.85| + 0.5*|hyb - 1.40|` (`MAJ-06`). |
| **Review 6** | ARGO Observational Validation | Verified 2021 counts (`49,033` rows, `3,825` profiles, `90` floats), caught `520` vs. `456` `0 m` error (`MAJ-02`), caught `pres`->`depth` silent rename (`+8.20 m` at 1,000 dbar) and unconverted in-situ $T$ vs. $\theta$ (`+0.1069 °C` at 1,000 m explaining 72% of GLORYS deep cold bias), flagged undisclosed GLORYS–Argo assimilation non-independence (`CRIT-03`), and flagged unaudited 2019 unfiltered QC & unquantified Stage-5 `position_qc=8` sensitivity (`MAJ-07`). |
| **Review 7** | Experimental Design Rigor | Verified 6-day purge buffers (`6 > T=5`) and training-only Z-score scaler, but flagged asymmetric `val_data` usage (`B8` ignores `val_data`), severe 4-epoch / 7%-subsample / 1-seed under-training, repeated 2020 Test inspection across `B8->B9->B10->Hybrid D1->B11` (`MAJ-04`), and seasonal confounding between 53-day Nov–Dec 2020 Test and 252-day Jan–Sep 2019/2021 Eval A (`MIN-04`). |
| **Review 8** | Statistical Analysis | Audited all 5 bootstrap schemes; caught 4-block degeneracy on 2020 Test (`p_two=0.001998` vs. 35 multisets), 1-day tail blocks on 365 d (verified via independent circular MBB sensitivity check: `[+0.2731, +0.3107]` vs. `[+0.2738, +0.3103]`), 60 uncorrected multiple tests, unmodeled spatial correlation, and misapplication of Phipson–Smyth permutation citation (`MAJ-05`). |
| **Review 9** | Live Independent Verification of All 30 References | Queried live DOI Handle API, Crossref REST API, and DataCite API for all 30 BibTeX entries (`100%` cited in text). Caught **1 completely fabricated/wrong author list** (`meng2023pgan`), **2 HTTP 404 broken DOIs** (`su2018jgr`, `mears2022ccmp_product`), **4 author given-name errors** (`han2019cnn`, `su2015indian`, `su2021lstm`, `taburet2019duacs`), 4 CMEMS DataCite year mismatches, and missing 2022–2025 literature (`CRIT-02`, `MIN-03`). |
| **Review 10** | PDF & IEEE Presentation Quality | Inspected all 18 PDF pages (`manuscript.pdf`). Found author/affiliation/funding placeholders, `(Manuscript Draft)` header, >12 undefined acronyms (`C3S`, `PO.DAAC`, `LN`, `CTD`, `RAMA`, `BGC-Argo`, etc.), `\resizebox` font scaling inconsistencies, unnumbered Eq. on L84–87, and late-floating figures (`Fig. 11` on p. 17) (`MAJ-09`, `MIN-05`). |

---

## 3. Detailed Classified Findings Ledger

### A. `CRITICAL` Findings (3 — Hard Blockers to Publication)

---

#### `CRIT-01`: Catastrophic `B1_Climatology` Coordinate-Hash / `b9_train_climatology.npz` Serialization Bug Invalidates the Entire Central Scientific Finding
- **Location:**  
  - Code root cause: `models/baselines.py` lines 221, 238–239; `scripts/train_b9_residual.py` lines 98–104; consumed by `scripts/evaluate_2019_generalization.py` lines 280–286, 371 and `scripts/evaluate_2021_generalization.py` lines 298–304, 389.  
  - Manuscript impact: Abstract (L35), Section I (L58), Section VI-A–B (L273–295), Section VII-B (L350), Section VIII-A (L419), Section X (L453–455), Tables IV, V, VI, VIII, IX, X, XI, and Figures 4, 5, 6, 8, 9, 11.
- **Evidence:**  
  1. In `models/baselines.py` line 221, `B1_Climatology.fit()` encodes coordinates as `coord_keys = np.round(lats, 2) * 1000.0 + np.round(lons, 2)`. On lines 238–239, it decodes them using floor division and modulo: `lat_val = round(float(u_key // 1000.0 * 1.0), 2)` and `lon_val = round(float(u_key % 1000.0), 2)`. For any fractional latitude (e.g., `lat = 5.25°N, lon = 45.00°E`), `u_key = 5295.0`, which decodes to the corrupted key **`(5.0, 295.0)`** instead of `(5.25, 45.0)`.
  2. Inside 2020 Training, Validation, and Test (`train_b10_ablations.py`, `train_b11_unified.py`), `B1_Climatology.predict()` applies the identical buggy formula (`(5.0, 295.0)`), which happens to be collision-free because domain longitude span (`60°`) is `< 250°`. Hence **2020 Test used 100% uncorrupted local spatial-depth means**.
  3. When `scripts/train_b9_residual.py` lines 98–104 persisted `results/exploratory/b9_train_climatology.npz`, it queried `b1_model.spatial_clim_map` using **true `(lat, lon)` tuples** `(5.25, 45.0)`. Every fractional-latitude row (`lat % 1.0 ∈ {0.25, 0.50, 0.75}` — **75 of 101 grid rows; 8,950 / 12,038 valid ocean cells = 74.35%**) missed the dictionary lookup and silently fell back to the spatially constant domain-mean profile `global_depth_clim` (`21,582 / 24,341` total grid cells = `88.67%` equal to `global_depth_clim`; `max |err| = 6.3163 °C`, `mean |err| = 0.9332 °C` on valid fractional ocean cells; `max |err| = 5.53e-5 °C` on the 26 integer-latitude rows).
  4. Independent forward-pass verification confirmed `b10_checkpoint.pt` and `b11_checkpoint.pt` paired with `b9_train_climatology.npz` match saved 2019/2021 `.npy` arrays to `≤ 3.8e-6 °C`, while diverging from saved 2020 Test `.npy` arrays by **`3.538 °C`** on valid cells.
  5. **Direct Empirical Proof (Zero Retraining — Same Frozen Checkpoints):** Both (a) stratifying the *already-saved* frozen `.npy` files into uncorrupted integer latitudes (`25.65%`) vs. corrupted fractional latitudes (`74.35%`), and (b) supplying the exact uncorrupted 2020 Days 0–252 spatial mean directly to the frozen B10, Hybrid D1, and B11 predictions completely invert the paper's central findings:

  | Horizon / Benchmark | Model | Reported ALL (Corrupted `.npz`) | Existing `.npy` Int-Lat ONLY (`25.65%` Uncorrupted) | Existing `.npy` Frac-Lat ONLY (`74.35%` Corrupted) | **Bug-Fixed ALL (Same Frozen Weights)** |
  | :--- | :--- | :---: | :---: | :---: | :---: |
  | **2019 Eval A (GLORYS Unw.)** | B8 | **0.8484** (Deep 0.6306) | 0.8504 (Deep 0.6357) | 0.8478 (Deep 0.6290) | 0.8484 (Deep 0.6306) |
  | | B10 | 1.2840 (Deep 1.1316) | **0.7941** (Deep 0.4113) | 1.3995 (Deep 1.2789) | **0.7990** (Deep 0.4089) |
  | | Hybrid D1 | 1.1453 (Deep 1.1316) | **0.7645** (Deep 0.4113) | 1.2336 (Deep 1.2789) | **0.7683** (Deep **0.4089**) |
  | | B11 | 1.1363 (Deep 1.1300) | **0.7726** (Deep 0.4131) | 1.2202 (Deep 1.2768) | **0.7772** (Deep 0.4106) |
  | **2021 Eval A (GLORYS Unw.)** | B8 | **0.8151** (Deep 0.6140) | 0.8159 (Deep 0.6163) | 0.8148 (Deep 0.6133) | 0.8151 (Deep 0.6140) |
  | | B10 | 1.2796 (Deep 1.1815) | 0.8273 (Deep 0.4637) | 1.3867 (Deep 1.3315) | 0.8311 (Deep 0.4619) |
  | | Hybrid D1 | 1.1362 (Deep 1.1815) | **0.7934** (Deep 0.4637) | 1.2160 (Deep 1.3315) | **0.7968** (Deep **0.4619**) |
  | | B11 | 1.1278 (Deep 1.1888) | **0.8060** (Deep 0.4685) | 1.2018 (Deep 1.3396) | **0.8102** (Deep 0.4661) |
  | **2021 Full Year (GLORYS Unw.)** | B8 | **0.8873** (Deep 0.6447) | 0.8871 (Deep 0.6452) | 0.8874 (Deep 0.6445) | 0.8873 (Deep 0.6447) |
  | | B10 | 1.3070 (Deep 1.1762) | 0.8890 (Deep 0.4693) | 1.4075 (Deep 1.3247) | 0.8921 (Deep 0.4679) |
  | | Hybrid D1 | 1.1794 (Deep 1.1762) | **0.8471** (Deep 0.4693) | 1.2572 (Deep 1.3247) | **0.8501** (Deep **0.4679**) |
  | | B11 | 1.1806 (Deep 1.1794) | **0.8650** (Deep 0.4696) | 1.2536 (Deep 1.3284) | **0.8690** (Deep 0.4677) |
  | **2021 Full Year ARGO (Pooled)** | GLORYS | 0.7520 | 0.7513 | 0.7523 | 0.7520 (Deep 0.4024) |
  | | B8 | **1.0751** | 1.0912 | 1.0700 | 1.0751 (Deep 0.7019) |
  | | B10 | 1.5421 | **1.0107** | 1.6750 | **1.0044** (Deep 0.4635) |
  | | Hybrid D1 | 1.4626 | **0.9875** | 1.5831 | **0.9801** (Deep **0.4635**) |
  | | B11 | 1.4817 | **1.0018** | 1.6035 | **1.0078** (Deep 0.4710) |
  | **2021 Eval A ARGO (Pooled)** | B8 vs. Hyb/B10/B11 | 1.0184 vs. 1.40–1.49 | — | — | B8 1.0184 vs. **Hyb 0.9284 / B10 0.9404 / B11 0.9514** |
  | **2019 Eval A ARGO (Pooled)** | B8 vs. Hyb/B10/B11 | 1.0900 vs. 1.29–1.33 | — | — | B8 1.0900 vs. **Hyb 0.9603 / B10 0.9658 / B11 0.9794** |

- **Why it matters:** Publishing this paper would place a completely false empirical claim ("reference-anchored residual models collapse out of year due to IOD/La Niña deep-ocean drift while B8 wins") into the peer-reviewed literature—leading to an immediate retraction once any reader inspects `b9_train_climatology.npz` or maps the striped latitude error of B10/Hybrid D1/B11.
- **Required correction:** Fix `B1_Climatology` coordinate indexing in `models/baselines.py` (use integer grid indices `(lat_idx, lon_idx)` or exact rounded tuple keys instead of float floor division), regenerate `b9_train_climatology.npz` with an automated unit test asserting `max|grid_clim_3d - B1.predict| < 1e-6` across **all 12,038 valid ocean cells**, re-run frozen out-of-year inference (2019 Eval A, 2021 Eval A, 2021 Full Year), re-run ARGO collocation and all statistical bootstraps, regenerate all tables and figures, and completely rewrite the Results, Physical Interpretation, and Conclusion around the true empirical behavior (including the genuine surviving finding that B8 retains a slight 2021 thermocline edge while Hybrid D1 / B11 dominate the deep ocean and overall ARGO accuracy).
- **Resolvable without new experiments?** **No** — requires fixing the pipeline code and re-executing out-of-year inference, ARGO collocation, and bootstrap evaluations (though frozen weights need not be retrained to repair the immediate evaluation, retraining with a genuine multi-year climatology is strongly recommended).

---

#### `CRIT-02`: Severe Bibliographic Integrity Failures — Wrong/Fabricated Author List, Two Non-Existent 404 DOIs, and Widespread Author Name Errors
- **Location:** `paper/ieee/references.bib` (entries `[4]`, `[12]`, `[13]`, `[15]`, `[16]`, `[17]`, `[24]`–`[27]`, `[29]`); `paper/ieee/tables/tab01_datasets.tex` (CCMP row); `paper/ieee/main.tex` L104.
- **Evidence:** Live automated queries against `https://doi.org/api/handles/`, Crossref REST API (`api.crossref.org/works/`), and DataCite API (`api.datacite.org/dois/`) across all 30 entries (`REFERENCE_VERIFICATION.json`) revealed:
  1. **`[17] meng2023pgan` (`10.1109/TNNLS.2021.3123968`) — COMPLETELY WRONG AUTHOR LIST:** BibTeX lists `Meng, Lingyu; Yan, Chen; Zhuang, Wei; Zhang, Wei; Yan, Xiao-Hai` (5 authors conflated from another paper). Crossref official metadata for this exact paper (*Physics-Guided Generative Adversarial Networks for Sea Subsurface Temperature Prediction*, IEEE TNNLS 34(7):3357–3370, 2023) is **`Meng, Yuxin; Rigall, Eric; Chen, Xueen; Gao, Feng; Dong, Junyu; Chen, Sheng`** (6 completely different authors!).
  2. **`[13] su2018jgr` — BROKEN 404 DOI + WRONG CO-AUTHOR GIVEN NAME:** BibTeX cites `10.1002/2017JC013491` (HTTP 404 Not Found) and `Li, Wenfang`. Live verified DOI is **`10.1002/2017JC013631`** (`https://agupubs.onlinelibrary.wiley.com/doi/10.1002/2017JC013631`) with co-author **`Li, Wene`**.
  3. **`[29] mears2022ccmp_product` (also printed in `Table I`) — NON-EXISTENT 404 DOI:** BibTeX and Table I cite `10.5067/CCMP3-6H431` (HTTP 404 Not Found). Live verified NASA PO.DAAC DOI for `CCMP_WINDS_10M6HR_L4_V3.1` is **`10.5067/CCMP-6HW10M-L4V31`** (`https://earthdata.nasa.gov/data/catalog/pocloud-ccmp-winds-10m6hr-l4-v3.1-3.1`).
  4. **Four additional peer-reviewed entries have erroneous author given names vs. Crossref:**
     - `[15] han2019cnn`: `Han, Ming; Feng, Yan; Zhao, Xue; Sun, Cheng` -> official **`Han, Mingxu; Feng, Yuan; Zhao, Xueli; Sun, Chunjian`**.
     - `[12] su2015indian`: `Wu, Xiaobin` -> official **`Wu, Xiangbai`**.
     - `[16] su2021lstm`: `Lin, Menghua` -> official **`Lin, Mengjing`**.
     - `[4] taburet2019duacs`: `Fournier, Frédéric` -> official **`Fournier, Florent`**.
  5. **Minor metadata errors:** All four CMEMS DataCite product entries (`[24]`–`[27]`) substitute `year = {2024}` for their official DataCite publication years (`2018`, `2015`, `2020`, `2021`). Note that `references.bib` header line 1 falsely claims `"Authentic, DOI-verified bibliography"`.
- **Why it matters:** Submitting a manuscript with fabricated author lists and dead 404 DOIs triggers immediate desk rejection and raises research-integrity red flags during IEEE editorial screening.
- **Required correction:** Replace every erroneous author list, given name, year, and DOI directly from Crossref/DataCite canonical records (`REFERENCE_VERIFICATION.json`), update Table I CCMP DOI to `10.5067/CCMP-6HW10M-L4V31`, add Mears et al. (2022, *Remote Sensing* 14(17):4230, `10.3390/rs14174230`) for CCMP v3.x, and re-run an automated CI BibTeX-vs.-Crossref verification check prior to submission.
- **Resolvable without new experiments?** **Yes.**

---

#### `CRIT-03`: Unconverted Physical Quantities/Units ($T$ vs. $\theta$; dbar vs. m) and Undisclosed GLORYS12V1–ARGO Assimilation Non-Independence
- **Location:** `scripts/execute_complete_argo_validation.py` L135–136; `paper/ieee/main.tex` Section VII-A–B (L314, L347–361), Section IX (L435); `paper/ieee/tables/tab08_argo_three_comparisons.tex`; `paper/ieee/figures/fig09_argo_performance_comparison.pdf` (PDF Fig. 8).
- **Evidence:**  
  1. **Pressure silently treated as geometric depth:** `execute_complete_argo_validation.py` lines 135–136 literally execute `df_raw = df_raw.rename(columns={"pres": "depth"})` without applying TEOS-10 / UNESCO gravity-dependent pressure-to-depth conversion (`gsw.z_from_p(pres, lat)`). At North Indian Ocean latitudes (~13–15°N), `p - z` equals `+1.27 m` at 200 dbar, `+3.53 m` at 500 dbar, `+5.28 m` at 700 dbar, and **`+8.20 m` at 1,000 dbar**.
  2. **In-situ temperature ($T$) compared directly against potential temperature ($\theta$):** GLORYS12V1 `thetao` (and all ML models trained on it) represents **potential temperature** ($\theta$), whereas IFREMER ERDDAP `ArgoFloats` `temp` is **in-situ temperature** ($T$, never converted via `gsw.pt0_from_t(SA, T, p)` because salinity `psal` was not even downloaded!). Computing the UNESCO (1983) adiabatic temperature difference $T - \theta$ across the 2021 ARGO mean temperatures ($S \approx 35.1$ PSU) shows:
     - `300 m`: $T - \theta = +0.0437\,^\circ\text{C}$
     - `500 m`: $T - \theta = +0.0655\,^\circ\text{C}$ (GLORYS bias shifts from `-0.0398` to `+0.0257 °C`)
     - `700 m`: $T - \theta = +0.0852\,^\circ\text{C}$ (GLORYS bias shifts from `-0.1417` to `-0.0566 °C` — **60% explained**)
     - `1,000 m`: $T - \theta = \mathbf{+0.1069\,^\circ\text{C}}$ (GLORYS bias shifts from `-0.1480` to `-0.0411 °C` — **72% explained!**)
  3. **Undisclosed non-independence of Comparison A (GLORYS12V1 vs. ARGO):** Lellouche et al. (2021) explicitly document that GLORYS12V1 assimilates delayed-mode and near-real-time Argo temperature/salinity profiles via reduced-order Kalman filtering. Thus GLORYS12V1's `0.7520 °C` RMSE against 2021 ARGO is an **in-sample assimilation residual**, NOT an independent out-of-sample observational validation like B8 vs. ARGO (`1.0751 °C`). Presenting Comparisons A and B side-by-side in Table VIII and Fig. 8 without highlighting this structural asymmetry misleads readers regarding the true ML-vs.-reanalysis generalization gap.
- **Why it matters:** Physical oceanography reviewers at *JGR: Oceans*, *RSE*, or *IEEE TGRS* consider equating $T$ with $\theta$ at 500–1,000 m, equating `dbar` with `m`, and treating assimilated reanalysis residuals as independent validation to be disqualifying methodological errors.
- **Required correction:** Re-download Argo profiles including `psal` and `psal_qc`, convert `pres` to geometric depth $z$ and `(psal, temp, pres)` to potential temperature $\theta$ via TEOS-10 (`gsw`), re-run ARGO collocation, and explicitly label Comparison A as **"Assimilated Reanalysis Residual (Non-Independent)"** in Section VII-B, Table VIII, and Fig. 8.
- **Resolvable without new experiments?** **Partially** — assimilation disclosure is textual, but TEOS-10 conversion requires re-running ARGO ingestion (with `psal`) and collocation.

---

### B. `MAJOR` Findings (9)

---

#### `MAJ-01`: Overstated "Satellite Embedding" Novelty & Missing Modern Spatiotemporal Baselines and 2022–2025 Literature
- **Location:** Title; Abstract; Section I (L55); Section II-B (L72); Section IV-B (L146–182).
- **Evidence:** B8 (`SpatiotemporalEmbeddingNet`) is a 203,791-parameter supervised 2-layer Conv2D (`3×3` = `0.75° × 0.75°`, ~80 km, smaller than North Indian Ocean mesoscale eddies) + 2-layer GRU (`T=5` days, shorter than baroclinic Rossby/Kelvin and monsoon intraseasonal oscillations) + 2-layer MLP trained end-to-end on masked MSE. No self-supervised pretraining, contrastive loss, embedding transfer evaluation, or latent-space visualization is performed. Related Work stops at 2021/2023 (citing only 5 ML subsurface papers: Ali 2004, Su 2015/2018/2021, Lu 2019, Han 2019, Meng 2023), omitting 2022–2025 ConvLSTM (e.g., DORS), Vision/Swin-Transformer hybrids (`Convformer`, `CSSP-ConvLSTM`), U-Net/3D-CNN full-field models, and operational observation-based 3D reconstruction benchmarks (ARMOR3D, EN4).
- **Why it matters:** ML and remote-sensing reviewers will challenge both the "satellite embedding" branding and the lack of comparison against contemporary spatiotemporal architectures and larger spatial/temporal receptive fields.
- **Required correction:** Either rename/reframe as a **supervised spatiotemporal Conv2D–GRU encoder–decoder** (dropping "satellite embedding" unless latent representation transfer/diagnostics are added), expand Section II to cover 2022–2025 ConvLSTM/Transformer/physics-guided ocean reconstruction and ARMOR3D/EN4, and benchmark against at least one modern spatiotemporal architecture (e.g., ConvLSTM or wider-patch U-Net/Transformer) and an operational observation-based benchmark (ARMOR3D or EN4).
- **Resolvable without new experiments?** **Partially** (reframing and literature review require no experiments; adding modern baselines or wider receptive fields requires new experiments).

---

#### `MAJ-02`: Four Direct Internal Numerical and Factual Contradictions Inside `main.tex` and Tables
- **Location:** `paper/ieee/main.tex` L209, L211, L294, L363, L438; `paper/ieee/manuscript.docx`; `paper/ieee/SOURCE_TRACEABILITY.md` L50; `paper/ieee/tables/tab04_master_performance.tex` L12, L23.
- **Evidence:** Independent raw-data recomputation (`NUMERICAL_INDEPENDENT_VERIFICATION.json`) detected four concrete internal discrepancies:
  1. **ARGO `0 m` count (`520` vs. `456`):** `main.tex` L363 & L438 (and `manuscript.docx` twice) state `520` matchups at `0 m` and `2,900–3,700` per subsurface level. Actual deduplicated 2021 ARGO CSV (`49,033` rows) contains **`456`** matchups at `0.0 m`, and subsurface counts span **`2,803` (20 m) to `3,766` (100 m)** (with `2,885` at 1,000 m and `2,915` at 30 m).
  2. **2020 Train & Val valid 3D target counts (`main.tex` vs. `Table II`):** `main.tex` L209 & L211 (and `SOURCE_TRACEABILITY.md` L50) state `38,266,227` (Train) and `7,261,248` (Val), contradicting `Table II` (`38,273,334` and `7,261,344`). Direct 2020 Zarr summation confirms `Table II` is exact (`Δ = -7,107` and `Δ = -96` errors in prose).
  3. **300 m 2021 RMSE prose error (`1.4309` vs. `1.4476`/`1.4765 °C`):** `main.tex` L294 states `"jumping from 0.5208 °C to 1.4309 °C at 300 m in 2021"`, contradicting `Table V` (`1.4476 °C` in 2021 Full Year) and 2021 Eval A (`1.4765 °C`). The number `1.4309` does not match 300 m in any horizon (`1.4308` is the 2021 ARGO deep-layer RMSE).
  4. **Float32 vs. float64 1-ULP discrepancies in `Table IV`:** Despite `main.tex` L199 asserting full float64 precision, `tab04` prints `2020 Test B8 Bias = -0.0234` (exact float64: `-0.0235`) and `2021 Eval A B10 MAE = 1.0020` (exact float64: `1.0019`).
- **Why it matters:** Internal contradictions between text and tables signal poor quality control and erode reviewer trust in every reported metric.
- **Required correction:** Generate all prose numbers and tables via automated LaTeX macros sourced from a single verified float64 JSON artifact after fixing `CRIT-01`.
- **Resolvable without new experiments?** **Yes.**

---

#### `MAJ-03`: Three Mutually Contradictory Sub-Basin Definitions & Mathematically Impossible Claim in Section VII-C and Table VI
- **Location:** `paper/ieee/main.tex` L83, L306, L363; `paper/ieee/tables/tab06_layer_and_basin.tex` L11; `paper/ieee/figures/fig01_study_region.pdf`, `fig04_argo_spatial_distribution.pdf` (PDF Fig. 10), `fig05_vertical_profiles.pdf` (PDF Fig. 9); `scripts/evaluate_2019_generalization.py` L145–146; `scripts/evaluate_2021_generalization.py` L130–132; `scripts/execute_complete_argo_validation.py` L294–295.
- **Evidence:**  
  1. `main.tex` L83 and `Table VI` column headers explicitly define Arabian Sea as `45–77.5°E` and Bay of Bengal as `77.5–105°E`, and Figs. 1, 9(a,b), and 10(b) plot `lon <= 77.5°E` (`36,677` ARGO rows = `74.8%`) vs. `lon > 77.5°E` (`12,356` rows = `25.2%`).
  2. Yet `Table VI` numbers (e.g., 2020 Test B8 `AS = 1.2155`, `BoB = 0.7390`) were **not** computed with `77.5°E` (which yields `1.2178` and `0.7315`); they were computed with `lat 5–25°N, lon 45–77°E` and `lat 5–25°N (or 23°N), lon 80–100°E`! Moreover, `evaluate_2019_generalization.py` uses `lon 77–100°E, lat <= 25°N` while `evaluate_2021_generalization.py` uses `lon 80–100°E, lat <= 23°N`.
  3. Worst of all, `main.tex` L363 makes a **mathematically impossible statement**: `"36,239 matchups (73.9%) reside in the Arabian Sea (<=77.5°E) versus 11,872 (24.2%) in the Bay of Bengal (>77.5°E; remaining 922 near boundary/southern margins)"`. A complementary partition at `77.5°E` covers 100% of points (`0` remaining). The `922` excluded rows are actually `496` matchups in `77°E < lon < 80°E` (south of India/Sri Lanka) plus `426` matchups with `lat > 25°N` (northern Arabian Sea/Gulf of Oman), excluded by `execute_complete_argo_validation.py` L294–295 (`lat<=25, 45<=lon<=77` and `lat<=25, 80<=lon<=100`). Meanwhile, Fig. 9(a,b) captions cite `N = 36,239` and `N = 11,872` even though the script actually plotted `N = 36,677` and `N = 12,356`!
- **Why it matters:** Mislabeling table headers, figure captions, and prose with incorrect geographic bounds constitutes a factual error in regional oceanography diagnostics.
- **Required correction:** Standardize a single explicit sub-basin definition across all scripts, tables, figures, and prose (either exhaustive `77.5°E` split or explicit `AS: 5–25°N, 45–77°E` / `BoB: 5–23°N, 80–100°E` with excluded margin explicitly stated) and recompute all regional summaries consistently.
- **Resolvable without new experiments?** **Yes.**

---

#### `MAJ-04`: Severe Under-Training (4 Epochs, 7% Subsample, Single Seed), Undisclosed B8 vs. B10/B11 Validation Asymmetry, and Iterative 2020 Test-Set Reuse
- **Location:** `models/baselines.py` L1225–1249; `models/b10_depth_aware.py` L255–278; `scripts/train_b10_ablations.py`; `scripts/evaluate_hybrid_depth_ensemble.py` L320–350; `scripts/train_b11_unified.py`; `paper/ieee/main.tex` Section III-C (L189), Section IV-C (L231), Section V.
- **Evidence:**  
  1. **Asymmetric validation selection:** `B8_EmbeddingModel.fit()` accepts `val_data` and ignores it completely (never computes validation loss, never restores best validation checkpoint, uses unseeded PyTorch initialization/shuffling yielding `±0.097 °C` single-depth variance across realizations). Conversely, `B10` and `B11` both restore the best validation-RMSE checkpoint with deterministic seeding.
  2. **Extreme under-training:** All models train for only **4 epochs** (~780 Adam steps at batch size `1,024`) on a single **7.0% random subsample** (`200,000 / 2,871,550` training columns) from 253 days of a single year (2020), with constant learning rate `1e-3`, zero LR scheduling, zero convergence curves, and `n = 1` training seed.
  3. **Adaptive 2020 test-set reuse:** Sequential model design (`B0–B8 -> B9 -> B10 -> Hybrid D1 [5 candidates all evaluated on 2020 Test] -> B11`) inspected 2020 Test RMSE after each stage, invalidating 2020 Test as an untouched holdout set.
- **Why it matters:** Comparing architectures trained for only 780 steps on 7% of a single year without convergence proof, multi-seed intervals, or matched early-stopping protocols cannot support generalizable architectural claims.
- **Required correction:** Train all compared models to convergence with identical deterministic validation-checkpointing protocols, full-data or multi-epoch schedules, LR scheduling, and multi-seed ensembles (`≥ 5` seeds), and disclose iterative 2020 test-set exposure transparently.
- **Resolvable without new experiments?** **No** (matched convergence & multi-seed training require new experiments; disclosing test-set reuse and B8 `val_data` omission is textual).

---

#### `MAJ-05`: Statistical Analysis Weaknesses — 4-Block Degeneracy, 1-Day Tail Blocks, Uncorrected Multiple Testing, Spatial Dependence, and Permutation Citation Misuse
- **Location:** `scripts/generate_audit_closeout_artifacts.py` L516–590; `paper/ieee/main.tex` Section VII (L373–406); `paper/ieee/tables/tab09_bootstrap_glorys_blocks.tex`, `tab10_bootstrap_argo_clusters.tex`.
- **Evidence:**  
  1. **4-block degeneracy (`Table IX` Scheme 5, 2020 Test):** 53 days divided into 14-day blocks yields only `4` blocks (`14+14+14+11`), having only $\binom{7}{4} = 35$ unique unordered multisets (`256` ordered draws). Reporting `p_two = 0.001998` from `B = 1,000` bootstrap replicates creates a false sense of statistical precision beyond the discrete support of 4 blocks (exact two-sided sign-test floor is `2 / 2^4 = 0.125`).
  2. **Unequal 1-day tail blocks:** Non-overlapping blocking on `365` days produces remainder `1` day (`365 = 26×14 + 1` and `365 = 52×7 + 1`), resampling Dec 31 alone with the same weight (`1/27` or `1/53`) as full 14-day/7-day blocks. Our independent circular moving-block bootstrap sensitivity check on 2021 Full Year (`Hybrid D1 - B8`) showed minor CI shift (`[+0.2731, +0.3107]` vs. `[+0.2738, +0.3103]` at `L=14 d`), confirming stability on 365 days, yet equal-length circular/stationary block bootstrap is strictly preferable.
  3. **Uncorrected multiple testing & spatial dependence:** 60 simultaneous hypothesis tests are reported across Tables IX (36) and X (24) without Holm–Bonferroni or Benjamini–Hochberg FDR adjustment, and GLORYS temporal block bootstraps treat daily domain-wide SSE sums as spatially independent fixed totals.
  4. **Conflating permutation and bootstrap theory:** `phipson2010pvalue` proves $(b+1)/(B+1)$ for **exact Monte Carlo permutation p-values under a sharp null**, not percentile bootstrap sign-exceedance counts centered at $\Delta_{\text{obs}}$.
- **Why it matters:** Statistical reviewers will reject `p = 0.001998` derived from 4 blocks and flag the permutation-vs.-bootstrap conflation.
- **Required correction:** Replace non-overlapping tail blocks with equal-length circular/stationary block bootstrap (`B ≥ 5,000`), omit or explicitly flag the degenerate 4-block 2020 Test scheme, apply Holm–Bonferroni / FDR control across all simultaneous comparisons, cite Hall & Wilson (1991) / Davison & Hinkley (1997) for centered-null bootstrap hypothesis testing, and add a spatial block bootstrap (or sub-basin cluster check) for GLORYS fields.
- **Resolvable without new experiments?** **Yes** (recomputable from daily/gridded prediction arrays after fixing `CRIT-01`).

---

#### `MAJ-06`: Three Incompatible Figure Numbering Systems Across Package Deliverables + Undisclosed Cherry-Picking & Missing Depth in Fig. 9(c)
- **Location:** `paper/ieee/main.tex`; `paper/ieee/manuscript.pdf`; `paper/ieee/manuscript.docx`; `paper/ieee/SOURCE_TRACEABILITY.md` Table 3; `scripts/generate_ieee_paper_figures_and_tables.py` L369–455; `paper/ieee/figures/fig05_vertical_profiles.pdf` (PDF Fig. 9).
- **Evidence:**  
  1. **Three conflicting figure numberings (`FIGURE_TABLE_AUDIT.json`):** For example, `fig04_argo_spatial_distribution` is **Fig. 10** in `manuscript.pdf`, **Fig. 8** in `manuscript.docx`, and **Fig. 4** in `SOURCE_TRACEABILITY.md`; `fig09_argo_performance_comparison` is **Fig. 8** in PDF, **Fig. 10** in DOCX, and **Fig. 9** in `SOURCE_TRACEABILITY.md`; `fig11_argo_qc_funnel` is **Fig. 7** in PDF/DOCX and **Fig. 11** in `SOURCE_TRACEABILITY.md`.
  2. **Undisclosed missing depth in Fig. 9(c):** The plotted cast (`profile_id = 2902200_2021-03-01T00:04`, Arabian Sea `12.862°N, 64.133°E`) contains only 14 of 15 canonical depths because `0.0 m` is absent; neither the figure nor caption identifies the omitted level.
  3. **Undisclosed cherry-picking of a `CRIT-01`-corrupted profile:** `generate_ieee_paper_figures_and_tables.py` line 446 explicitly searched for a cast minimizing `abs(b8_r - 0.85) + 0.5 * abs(hyb_r - 1.40)`—targeting a large B8-over-Hybrid gap—without disclosing any selection criterion in the caption. Worse, `12.862°N` maps to canonical grid row `12.75°N` (fractional latitude), meaning the Hybrid D1 error shown in Fig. 9(c) is directly inflated by `CRIT-01`!
- **Why it matters:** Cross-document numbering mismatches confuse editors/reviewers during production, and undisclosed profile cherry-picking undermines visual evidence integrity.
- **Required correction:** Rename figure files sequentially (`fig01`..`fig11`) matching exact appearance order in `main.tex`, synchronize `manuscript.docx` and `SOURCE_TRACEABILITY.md`, state the missing depth explicitly if <15 levels exist, and replace the cherry-picked profile with an objectively selected cast (e.g., exact median-RMSE profile or 25th/50th/75th percentile casts across both basins) after fixing `CRIT-01`.
- **Resolvable without new experiments?** **Yes.**

---

#### `MAJ-07`: Incomplete Multi-Year ARGO QC Audit (2019 Unaudited) and Unquantified Stage-5 `position_qc = 8` Impact
- **Location:** `paper/ieee/main.tex` Section VII-A (L318–323), Section IX Limitation 5 (L438); `paper/ieee/tables/tab07_argo_qc_funnel.tex`.
- **Evidence:** The live unfiltered ERDDAP multi-field QC audit (`audit_argo_unfiltered_qc.py`) was executed **solely for 2021**; the `37,700` matchups from 2019 (`data/raw/argo/argo_profiles_2019-01-01_2019-09-09.csv`, which suffered from the exact same `download_argo.py` temperature-only prefiltering bug) were never audited for `pres_qc`, `position_qc`, or `time_qc`. Furthermore, while `11,436` records with `position_qc = 8` (interpolated coordinates) were found in Stage 2 of 2021, the paper never reports how many of those entered the final `49,033` Stage-5 matchups or whether excluding them alters any RMSE metric.
- **Why it matters:** Claiming "audited independent ARGO observational benchmark" across 2019 and 2021 requires uniform multi-field QC verification on both years and a sensitivity check on `position_qc = 8`.
- **Required correction:** Run the identical live unfiltered ERDDAP QC audit for 2019 (`2019-01-01` to `2019-09-09`), report exact Stage-5 `position_qc = 8` counts, and report sensitivity RMSEs with strict all-four `{1,2}` filtering.
- **Resolvable without new experiments?** **Yes.**

---

#### `MAJ-08`: Coastal Land-Padding Contamination (Zero-Fill Without Mask Channel) and Non-Conservative Spatial Downsampling Aliasing
- **Location:** `preprocessing/regrid.py` L84–111; `preprocessing/spatial_temporal_context.py` L83–101; `scripts/evaluate_2019_generalization.py` L397, L535; `paper/ieee/main.tex` Section III-C (L112, L119).
- **Evidence:**  
  1. Coastal land cells (NaNs inside `3×3` patches) are replaced by `0.0` (the standardized training mean: `SST = 28.80 °C, SSS = 34.56 PSU, SLA = +0.113 m`) without concatenating a binary ocean-validity mask channel. Thus Conv2D filters near coastlines (e.g., Somali/Oman upwelling zones) cannot distinguish land pixels from average open-ocean pixels, injecting artificial horizontal gradients precisely where Arabian Sea errors peak.
  2. `regrid.py` downsamples OSTIA (`0.05° -> 0.25°`, 5× coarser) and GLORYS12V1 (`0.083° -> 0.25°`, 3× coarser) using pointwise bilinear interpolation (`RegularGridInterpolator`) rather than area-conservative averaging or anti-aliasing filtering, introducing sub-grid spatial aliasing across sharp coastal fronts.
- **Why it matters:** Both preprocessing artifacts degrade coastal/upwelling fidelity in the Arabian Sea without physical justification.
- **Required correction:** Document both limitations explicitly in any interim revision; for a definitive resubmission, append a binary ocean-mask channel to the spatial input tensor (8th channel) and adopt conservative/box-averaged regridding when coarsening `0.05°`/`0.083°` fields to `0.25°`.
- **Resolvable without new experiments?** **Partially** (disclosure is textual; fixing inputs requires retraining).

---

#### `MAJ-09`: Incomplete Publication Metadata, Draft Artifacts, and IEEE Presentation Gaps
- **Location:** `paper/ieee/main.tex` L27–30, L84–87, L100–104, L157–159, L191, L313, L394, L442, L457; `paper/ieee/tables/tab03_model_comparison.tex`; `paper/ieee/manuscript.pdf` pp. 1–18.
- **Evidence:**  
  1. Placeholder author block (`Satellite Embedding Research Team`), withheld affiliations/emails/ORCIDs, missing funding/acknowledgment and data/code availability statements, and running header reading `(Manuscript Draft)`.
  2. Over a dozen acronyms are used without expansion on first appearance in body text/tables: `C3S`, `PO.DAAC`, `ERDDAP`, `PSU`, `UTC`, `MAE`, `CI`, `QC`, `BN`, `ReLU`, `CTD`, `RAMA`, `BGC-Argo`, and `LN` (in Table III). (`NRT` is expanded redundantly as `"real-time near-real-time (NRT)"` on L442!)
  3. Unnumbered display equation for $\mathcal{Z}$ (L84–87); `\resizebox{\textwidth}{!}` shrinks font sizes inconsistently across Tables I, III, IV, VI, and VII relative to IEEEtran 8 pt standard; `Fig. 11` (`fig10_bootstrap_ci.pdf`) floats onto page 17 inside Section IX/X, two pages after Section VII (p. 15).
- **Why it matters:** Fails IEEE *TGRS* formatting and submission-completeness checks.
- **Required correction:** Populate authentic author/affiliation/funding/availability sections, remove `(Manuscript Draft)`, expand every acronym on first use, fix `"real-time near-real-time"` typo, eliminate `\resizebox` distortion via clean column widths, and tune float placement (`[t]`/`[!t]` + `\clearpage` only if appropriate) so figures stay near their sections.
- **Resolvable without new experiments?** **Yes.**

---

### C. `MINOR` Findings (5)

- **`MIN-01` [Review 3 — B11 Checkpoint Provenance Documentation Gap]:** `results/exploratory/B11_unified_results.json` records `b11_exp_c1_checkpoint.pt` (`b822a8b4...`), whereas `main.tex` and `SOURCE_TRACEABILITY.md` record `b11_checkpoint.pt` (`4108ec6b...`). Independent PyTorch state-dict inspection proved **0.0 maximum tensor difference** (identical weights; hash differs solely due to ZIP metadata wrapper). *Correction:* Document this explicitly in `SOURCE_TRACEABILITY.md`. *Resolvable without new experiments:* **Yes.**
- **`MIN-02` [Review 4 — Float64 Rounding Boundary Proximity]:** Exact 12-decimal `2021 Full Year` B8 unweighted RMSE is `0.887349749325` (`2.5 × 10^-7 °C` below `0.88735`). *Correction:* Note rounding sensitivity in `REPRODUCIBILITY.md` alongside `0.979638`. *Resolvable without new experiments:* **Yes.**
- **`MIN-03` [Review 9 — Mismatched CCMP Version Citation]:** `main.tex` L104 cites `mears2019ccmp` (CCMP v2.1 NRT) for CCMP v3.1 instead of Mears et al. (2022, *Remote Sensing* 14(17):4230, `10.3390/rs14174230`). *Correction:* Add Mears et al. (2022) and retain Atlas (2011) + Mears (2019) as historical lineage. *Resolvable without new experiments:* **Yes.**
- **`MIN-04` [Review 7 — Seasonal Confounding Between 2020 Test and 2019/2021 Eval A]:** 2020 Test spans Nov 9–Dec 31 (53 d, northeast monsoon onset), whereas 2019/2021 Eval A spans Jan 1–Sep 9 (252 d, winter through peak southwest monsoon). Table IV and Fig. 4 visually juxtapose them without a calendar-matched **Nov 9–Dec 31, 2021 (`Eval C`)** slice (which can be sliced directly from existing `2021_full_year` predictions!). *Correction:* Add a calendar-matched Nov 9–Dec 31, 2021 comparison column to isolate interannual shift from seasonal shift cleanly. *Resolvable without new experiments:* **Yes** (sliced from existing 2021 Full Year arrays once `CRIT-01` is repaired).
- **`MIN-05` [Review 5 — Redundant `"real-time near-real-time"` & Minor Caption/Float Drift]:** Line 442 reads `"real-time near-real-time (NRT)"`; PDF Figs. 9–11 appear 1–2 pages after first reference. *Correction:* Proofread prose and adjust float ordering. *Resolvable without new experiments:* **Yes.**

---

### D. `OBSERVATION` Findings (3 — Constructive Audit Notes)

- **`OBS-01` (Metric Transcription Integrity on Frozen Arrays):** Aside from the 4 specific text/table errors (`MAJ-02`) and basin-bound mislabeling (`MAJ-03`), all persisted `.npy` prediction arrays reproduce Tables IV, V, VIII, IX, and X to `≤ 0.0001 °C`, and `b8_checkpoint.pt` cryptographically reproduces its saved predictions across all four horizons (`≤ 1.14e-5 °C`). The failure in `CRIT-01` was an **honest, undetected upstream software bug**, not post-hoc data fabrication.
- **`OBS-02` (Genuine Surviving Scientific Signal Post-`CRIT-01`):** Even after correcting `CRIT-01`, an authentic, physically meaningful vertical trade-off remains: in **2021 Full Year** and **2021 Eval A**, reference-free B8 retains a modest advantage inside the **thermocline (50–200 m)** (`1.3160 °C` vs. Hybrid D1 `1.3627 °C` and B11 `1.4163 °C` in 2021 Full Year; `1.1788` vs. `1.2625` / `1.3078 °C` in 2021 Eval A), while reference-anchored residual learning (Hybrid D1 / B11) strongly outperforms B8 in the **deep ocean (300–1,000 m)** (`0.4679` vs. `0.6447 °C`) and on **overall independent ARGO validation** (`0.9801` vs. `1.0751 °C`). This is a far more realistic and defensible oceanographic result than an implausible 1-year deep-ocean tripling.
- **`OBS-03` (Strong Practices Worth Preserving):** The explicit epistemic claim-evidence taxonomy (Table XI), strict separation of reanalysis-vs.-ARGO / ML-vs.-ARGO / ML-vs.-GLORYS-at-ARGO comparisons (Table VIII), float-clustered ARGO bootstrapping, and live ERDDAP unfiltered QC auditing (Table VII) are exemplary scientific governance practices that should be retained and extended after pipeline repair.

---

## 4. Prioritized Correction & Resubmission Plan

### Phase 1 — Mandatory Hard-Blocker Pipeline & Re-Evaluation Repair (Required Before Any Resubmission)
1. **Fix `CRIT-01`:** Repair `models/baselines.py` (`B1_Climatology` coordinate keying) and `scripts/train_b9_residual.py`; regenerate `b9_train_climatology.npz` with an automated unit test verifying `max|grid_clim_3d - B1.predict| < 1e-6` across all 12,038 valid ocean cells; re-run frozen out-of-year inference (2019 Eval A, 2021 Eval A, 2021 Full Year) + add calendar-matched Nov 9–Dec 31, 2021 (`MIN-04`).
2. **Fix `CRIT-03`:** Re-ingest 2019 and 2021 ARGO profiles from IFREMER ERDDAP including `psal`, `psal_qc`, `pres_qc`, `position_qc`, and `time_qc`; convert `pres` (dbar) -> geometric depth $z$ (m) and `(psal, temp, pres)` -> potential temperature $\theta$ via TEOS-10 (`gsw`); re-run collocation; run 2019 unfiltered QC audit & Stage-5 `position_qc=8` sensitivity (`MAJ-07`); label Comparison A explicitly as an **assimilated (non-independent) reanalysis residual**.
3. **Fix `MAJ-05` & `MAJ-03`:** Unify sub-basin masks to one consistent geographic definition across all scripts/tables/figures; recompute all bootstraps using equal-length circular/stationary block bootstrap (`B ≥ 5,000`), remove/flag the degenerate 4-block 2020 Test 14-day test, and apply Holm–Bonferroni/FDR multiple-testing adjustment.

### Phase 2 — Mandatory Manuscript, Bibliography, Figure, and Table Reconstruction
4. **Rewrite Scientific Narrative Around Verified Post-`CRIT-01` Results:** Update Abstract, Sections I, VI, VII, VIII, IX, X, and Table XI to reflect the true empirical performance (Hybrid D1 / B11 outperforming B8 overall and in the deep ocean/ARGO, alongside B8's 2021 thermocline behavior).
5. **Fix `CRIT-02` & `MIN-03`:** Correct `meng2023pgan` authors, replace broken 404 DOIs (`10.1002/2017JC013631` and `10.5067/CCMP-6HW10M-L4V31` in both `references.bib` and Table I), fix the 4 erroneous author given names, correct CMEMS DataCite years, and add Mears et al. (2022) plus 2022–2025 ConvLSTM/Transformer/TEOS-10/ARMOR3D/EN4 citations.
6. **Fix `MAJ-02`, `MAJ-06`, `MAJ-09`:** Regenerate all 11 figures and 11 tables programmatically from one verified float64 JSON; rename figure files sequentially `fig01`..`fig11` matching exact PDF/DOCX/`SOURCE_TRACEABILITY.md` order; replace the cherry-picked Fig. 9(c) cast with an objectively selected profile; populate real author/affiliation/funding/code-availability blocks; remove `(Manuscript Draft)`; expand all acronyms on first use.

### Phase 3 — Strongly Recommended Experimental Strengthening for Top-Tier Acceptance (*IEEE TGRS* / *RSE* / *JGR: Oceans*)
7. **Fix `MAJ-04` & `MAJ-08`:** Train all models under identical deterministic validation-checkpointing protocols to full convergence (with LR scheduling, ≥5 random seeds, binary land-mask channel, and conservative regridding), preferably on multi-year training data (e.g., 2015–2019) using a genuine multi-year climatology reference rather than a single-year 2020 mean.
8. **Fix `MAJ-01`:** Reframe terminology away from "satellite embedding" (or add genuine latent-space/transfer analysis) and benchmark against at least one modern spatiotemporal deep learning baseline (ConvLSTM or Transformer hybrid with larger receptive field) and one operational observation-based benchmark (ARMOR3D or EN4).
