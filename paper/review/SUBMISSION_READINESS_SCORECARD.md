# Submission Readiness Scorecard

**Manuscript Audited:** *Satellite Embedding-Based Deep Learning for Depth-Wise Subsurface Ocean Temperature Reconstruction in the North Indian Ocean*  
**Base Branch / Commit:** `paper/ieee-manuscript` @ `082c3cef238fdde0c878b67aa44254bb172108c9`  
**Review Branch:** `paper/adversarial-review` (Zero modifications made to `paper/ieee/*`)  
**Overall Recommendation:** **`REJECT`** (Not ready for submission; invalidated central empirical claim due to upstream serialization bug + critical bibliographic and physical validation defects)

---

## 1. Domain-by-Domain Readiness Matrix (10 Mandatory Review Axes)

| Review Axis | Domain | Score (0–10) | Status | Critical | Major | Minor | Blocking Submission? |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Scientific Contribution & Novelty | **4.0 / 10** | Weak / Overframed | 0 | 1 | 0 | Yes (needs reframing & SOTA context) |
| **2** | Dataset & Preprocessing Integrity | **2.0 / 10** | **FAIL (Pipeline Bug)** | 1* | 2 | 0 | **HARD BLOCKER (`CRIT-01`)** |
| **3** | Model Identity & Reproducibility | **3.5 / 10** | **FAIL (2020 vs OOY Mismatch)** | 1* | 0 | 1 | **HARD BLOCKER (`CRIT-01`)** |
| **4** | Independent Numerical Verification | **4.5 / 10** | **FAIL (4 Text/Table Errors + Bug)** | 1* | 1 | 1 | **HARD BLOCKER (`CRIT-01`, `MAJ-02`)** |
| **5** | Figure & Table Forensics | **3.0 / 10** | **FAIL (Invalidated + 3 Numbering Schemes)** | 0 | 2 | 1 | **YES (`MAJ-03`, `MAJ-06`)** |
| **6** | ARGO Observational Validation | **3.0 / 10** | **FAIL (T vs $\theta$, dbar vs m, Assimilation)** | 1 | 2 | 1 | **HARD BLOCKER (`CRIT-03`)** |
| **7** | Experimental Design Rigor | **4.5 / 10** | Weak (Single Seed, 4 Ep, 7% Subsample) | 0 | 1 | 1 | Yes (`MAJ-04`) |
| **8** | Statistical Analysis & Inference | **5.0 / 10** | Flawed (4-Block, 1-Day Tail, No MTC) | 0 | 1 | 0 | Yes (`MAJ-05`) |
| **9** | Reference & Citation Integrity | **1.5 / 10** | **FAIL (Wrong Authors + 2 Broken DOIs)** | 1 | 0 | 1 | **HARD BLOCKER (`CRIT-02`)** |
| **10** | PDF & IEEE Presentation Quality | **5.5 / 10** | Draft Only (Placeholders, Acronyms, Floats) | 0 | 1 | 0 | Yes (`MAJ-09`) |
| **TOTAL** | **Composite Weighted Readiness** | **3.65 / 10** | **`REJECT` (Do Not Submit)** | **3 unique** | **9 unique** | **5 unique** | **YES — 3 Critical + 9 Major Blockers** |

*\*`CRIT-01` (the `B1_Climatology` / `b9_train_climatology.npz` fractional-latitude corruption bug) spans Domains 2, 3, and 4 simultaneously and invalidates the central results in Domains 5, 6, 8, and 10.*

---

## 2. Hard Gate Checklist for Target Venues (*IEEE TGRS*, *Remote Sensing of Environment*, *JGR: Oceans*)

| Submission Gate | Pass / Fail | Blocking Reason |
| :--- | :---: | :--- |
| **Gate 1: Central empirical claim verified bug-free** | **FAIL** | `CRIT-01`: 74.35% of ocean grid cells in `b9_train_climatology.npz` were overwritten by `global_depth_clim`. Fixing the bug reverses the paper's headline conclusion (Hybrid D1 & B11 beat B8 on every GLORYS and ARGO horizon). |
| **Gate 2: Physical quantity & unit consistency** | **FAIL** | `CRIT-03`: In-situ Argo `temp` ($T$) compared to potential temperature ($\theta$) without TEOS-10 conversion (`+0.1069 °C` adiabatic bias at 1,000 m); `pres` (dbar) silently renamed to `depth` (m) (`+8.20 m` offset at 1,000 dbar); GLORYS–Argo assimilation non-independence undisclosed. |
| **Gate 3: 100% live-verified authentic bibliography** | **FAIL** | `CRIT-02`: `meng2023pgan` has 5 fabricated/wrong authors; `su2018jgr` (`10.1002/2017JC013491`) and `mears2022ccmp_product` (`10.5067/CCMP3-6H431`) return HTTP 404; 4 more entries have erroneous author given names. |
| **Gate 4: Zero internal numeric / geographic contradictions** | **FAIL** | `MAJ-02` & `MAJ-03`: ARGO `0 m` count (`520` vs actual `456`), Train/Val valid 3D targets (`main.tex` vs `Table II`), `300 m` 2021 RMSE (`1.4309` vs `1.4476`/`1.4765`), and three contradictory sub-basin definitions (`77.5°E` vs `45–77°E`/`80–100°E`). |
| **Gate 5: Cross-document figure & table synchronization** | **FAIL** | `MAJ-06`: `manuscript.pdf`, `manuscript.docx`, and `SOURCE_TRACEABILITY.md` disagree on figure numbering; Fig. 9(c) omits `0 m` without disclosure and was cherry-picked on a `CRIT-01`-corrupted latitude. |
| **Gate 6: Sound statistical inference** | **FAIL** | `MAJ-05`: 4-block 14-day bootstrap on 2020 Test reports `p_two = 0.001998`; 1-day tail blocks on 365 d; 60 uncorrected multiple tests; permutation p-value citation misapplied to percentile bootstrap. |
| **Gate 7: Publication metadata & IEEE compliance** | **FAIL** | `MAJ-09`: Author/affiliation/funding placeholders, `(Manuscript Draft)` header, undefined acronyms (`C3S`, `PO.DAAC`, `LN`, `CTD`, `RAMA`, etc.), late-floating figures. |
| **Gate 8: Immutable manuscript integrity during review** | **PASS** | All 5 files in `paper/ieee/` verified untouched (100% SHA-256 match vs. commit `082c3ce`). |

---

## 3. Summary of Finding Counts & Experiment Requirements

| Severity | Count | Resolvable Without New Experiments (Text / Code / Re-Eval Only) | Requires Re-Running Frozen Inference / ARGO Collocation | Requires New Model Training / New Baselines |
| :--- | :---: | :---: | :---: | :---: |
| **`CRITICAL`** | **3** | 1 (`CRIT-02`) | **2** (`CRIT-01` frozen re-eval; `CRIT-03` TEOS-10 ARGO re-collocation) | 0 strictly required (recommended for `CRIT-01` multi-year clim) |
| **`MAJOR`** | **9** | 6 (`MAJ-02`, `MAJ-03`, `MAJ-05`, `MAJ-06`, `MAJ-07`, `MAJ-09`) | 0 | **3** (`MAJ-01` SOTA baselines; `MAJ-04` multi-seed/full training; `MAJ-08` land-mask/anti-aliased regrid) |
| **`MINOR`** | **5** | 5 (`MIN-01`–`MIN-05`) | 0 | 0 |
| **`OBSERVATION`** | **3** | N/A (constructive strengths & surviving signal) | — | — |

---

## 4. Expected Decision After Remediation

- **If ONLY `CRIT-01` (frozen re-evaluation), `CRIT-02`, `CRIT-03`, and all `MAJOR` text/figure/statistical fixes are completed (without new model training):** Manuscript becomes scientifically truthful and internally consistent, with an inverted headline finding (Hybrid D1 / B11 outperforming B8 overall and on ARGO, while B8 edges out residual models in the 2021 thermocline). Expected venue outcome: **`MAJOR REVISION`** at *IEEE TGRS* / *JGR: Oceans* (reviewers will still push for multi-year climatology, multi-seed training beyond 4 epochs/7% subsample, and modern ConvLSTM/Transformer baselines).
- **If `CRIT-01`–`CRIT-03` + multi-year climatology + full multi-seed training + SOTA baselines (`MAJ-01`, `MAJ-04`, `MAJ-08`) are completed:** Strong candidate for **`MINOR REVISION` / `ACCEPT`** at *IEEE Transactions on Geoscience and Remote Sensing* or *Remote Sensing of Environment*.
