# Forensic Audit: Holdout Integrity, Historical Data Exposure, and Temporal Overlap

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Repository:** `C:\Users\ASUS\Downloads\code`  
**Branch:** `research/independent-verification`  
**Audit Date:** November 20, 2026  

---

## 1. Executive Summary & Mandatory Classification Change

> [!WARNING]
> **MANDATORY RECLASSIFICATION**:  
> Historical remediation documentation described the late-year 2021 evaluation interval (Days 312–364, November 9–December 31, 2021) as a *"pristine blind benchmark"*.  
> **This audit completely disproves that claim.**  
> Git commit archaeology establishes that the entire 365 calendar days of 2021—including Days 312–364—were downloaded, preprocessed into Zarr stores, and evaluated in multiple pre-remediation commits dating back to **October 26, 2026**.  
> In accordance with scientific peer review standards, **this window MUST be designated as**:  
> **"Separately reported late-year 2021 evaluation period"**  
> Furthermore, 2021 Eval A (252 days), 2021 Eval C (53 days), and 2021 Full Year (365 days) are temporal slices of the exact same calendar year; **they must NEVER be characterized as three independent experimental replications**.

---

## 2. Chronological Archaeology of 2021 Data Exposure

A systematic search of Git commit history identifies the exact dates, commits, and reports where 2021 Days 312–364 were first exposed:

### 2.1 First Exposure: Commit `e998461` (October 26, 2026)
- **Commit**: `e998461a9280434faa9a029c6d2cb5ed46efa4d5`
- **Date**: Monday, October 26, 2026, 20:58:07 +0530
- **Commit Message**:
  > *"feat(2021-generalization): audit 2019 methods, pre-register protocol, and execute 2021 out-of-year evaluation (Eval A & B)... Downloaded and harmonized full 365 calendar days of 2021 authentic observations across all 7 streams... Executed strict zero-leakage evaluation of B8, B10, Hybrid D1, and B11 on Evaluation A (252 days) and Evaluation B (365 days)."*
- **Evidence**: In this commit, "Evaluation B" was explicitly defined as all 365 calendar days of 2021 (January 1 to December 31, 2021). The predictions and loss metrics for Days 312–364 were generated and recorded in `reports/exploratory/GENERALIZATION_2021_REPORT.md`.

### 2.2 Second Exposure: Commit `5e55dbb` (November 17, 2026)
- **Commit**: `5e55dbbabc7b9c47529a97ceaa1fb4bfa71a527c`
- **Date**: Tuesday, November 17, 2026, 17:16:12 +0530
- **Evidence**: `real_ml_dataset_2021_full_year_surface.zarr` and `target.zarr` were committed and evaluated across all 15 depths in `results/exploratory/complete_four_model_depth_comparison.json`. Days 312–364 were an active subset of this analysis.

### 2.3 Creation of the "Eval C" Slice in Remediation
When the adversarial review criticized the 2020 Test evaluation for lacking a calendar-matched out-of-year comparison, remediation scripts partitioned the already-existing 2021 Full Year dataset into:
- Days 0–251 (January 1–September 9): Eval A (252 days)
- Days 312–364 (November 9–December 31): Eval C (53 days)
Eval C was sliced to match the exact 53-day calendar window of the 2020 Test set (Days 313–365 of leap year 2020). While this slicing is scientifically valuable for isolating seasonal effects from interannual shifts, **the underlying data had already been evaluated twice in earlier commits**.

---

## 3. Date-Range Overlaps & Dependency Analysis

The table below documents the exact temporal intervals and structural dependencies among the three 2021 evaluation sets:

| Evaluation Window | Start Date | End Date | Calendar Days | Leap-Year Day Indices | Non-Leap Day Indices | Total 0.25° Column Matches | Valid 3D Target Observations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2021 Eval A** | 2021-01-01 | 2021-09-09 | 252 | 0..251 | 0..251 | 2,860,200 | 38,122,056 |
| **2021 Eval C** *(Late-Year)* | 2021-11-09 | 2021-12-31 | 53 | — | 312..364 | 601,550 | 8,017,734 |
| **2021 Full Year** | 2021-01-01 | 2021-12-31 | 365 | — | 0..364 | 4,142,750 | 55,216,470 |

### 3.1 Pairwise Overlap Breakdown
1. **Eval A vs. Full Year**:
   - Overlap: Exactly **252 days** (January 1 to September 9, 2021).
   - Proportion: 100.0% of Eval A is contained within Full Year; 69.04% of Full Year consists of Eval A.
   - Independence Status: **Completely dependent** ($\text{Eval A} \subset \text{Full Year}$).
2. **Eval C vs. Full Year**:
   - Overlap: Exactly **53 days** (November 9 to December 31, 2021).
   - Proportion: 100.0% of Eval C is contained within Full Year; 14.52% of Full Year consists of Eval C.
   - Independence Status: **Completely dependent** ($\text{Eval C} \subset \text{Full Year}$).
3. **Eval A vs. Eval C**:
   - Overlap: **0 days** (disjoint in time).
   - Buffer / Gap: Exactly **60 days** (September 10 to November 8, 2021: Days 252–311).
   - Independence Status: Disjoint in calendar time, but **physically dependent** as both sample the same regional ocean circulation during the 2021 calendar year using the identical static 2020 climatology.

---

## 4. Methodological & Statistical Implications

1. **No Inflation of Replication Count**:  
   Reporting Eval A, Eval C, and Full Year as separate rows in a table is valid only when presented as **different temporal aggregations of a single evaluation year (2021)**. A paper must never claim to have evaluated "three distinct post-2020 generalization benchmarks." The true independent out-of-year benchmarks are:
   - **2019 Eval A** (an entirely separate calendar year, 252 days);
   - **2021 Full Year** (a single continuous post-training year, 365 days).
2. **Impact on Multiple Hypothesis Testing**:  
   Because Full Year contains Eval A and Eval C, hypothesis tests conducted on these three sets are positively correlated. While Benjamini–Hochberg False Discovery Rate (FDR) control remains mathematically valid under positive regression dependency (PRDS), treating the three tests as independent evidence overstates statistical power. True confirmatory evidence rests on 2019 Eval A and 2021 Full Year.
3. **Scientific Value of the Late-Year Period**:  
   Despite not being a pristine blind holdout, the late-year period (Nov 9–Dec 31) serves a vital scientific function: it enables a **seasonally matched comparison** with 2020 Test (Nov 9–Dec 31). By comparing identical calendar days across years, researchers eliminate seasonal mixed-layer deepening and winter convection as confounding variables, proving that Hybrid D1's superiority ($0.9638^\circ\text{C}$ vs. B8's $1.0100^\circ\text{C}$) is interannual rather than seasonal.
