# IEEE Manuscript V2: Reproduction Guide and Verification Protocol

This document provides complete, deterministic instructions for independently reproducing every figure, table, metric, and document in the `paper/ieee-v2/` publication package from frozen source arrays.

---

## 1. Environment and System Requirements

- **Operating System:** Windows 10/11 x64 or Linux x86_64
- **Python Version:** Python 3.11+
- **TeX Engine:** pdfTeX / TeX Live 2026 (TinyTeX distribution verified)
- **Key Python Packages:**
  - `numpy >= 1.24`
  - `scipy >= 1.10`
  - `pandas >= 2.0`
  - `xarray >= 2023.0`
  - `zarr >= 2.14`
  - `torch >= 2.0`
  - `matplotlib >= 3.7`
  - `gsw >= 3.6.23` (Gibbs SeaWater Oceanographic Toolbox)
  - `python-docx >= 1.1.0`

---

## 2. Source Artifact Dependencies and Checksums

All tables and figures are populated directly from independently verified source artifacts. Verify these files prior to reproduction:

| Artifact Path | Description | Verified Status |
|:---|:---|:---:|
| `results/independent_verification/master_metrics_reproduction.json` | 15-depth RMSE, pooled metrics, layer/basin metrics | **Verified** |
| `results/independent_verification/argo_comparison_matrix.json` | Three-way separated ARGO comparisons (A, B, C) | **Verified** |
| `results/independent_verification/argo_thermodynamic_check.json` | TEOS-10 conversion checks & 35,521 ERDDAP reconciliation | **Verified** |
| `results/independent_verification/bootstrap_reproduction.json` | Circular MBB, float clustering, Holm/FDR multiple testing | **Verified** |
| `results/independent_verification/seed_level_results.json` | 9 checkpoints, 24 prediction arrays, multi-seed metrics | **Verified** |
| `results/remediation/argo/argo_teos10_collocated_2021_full_year_strict_qc.csv` | 34,334 collocated ARGO matchups (2021 Full Year) | **Verified** |
| `results/remediation/argo/argo_teos10_collocated_2019_evalA_strict_qc.csv` | 33,352 collocated ARGO matchups (2019 Eval A) | **Verified** |
| `results/remediation/bibliography/references_corrected.bib` | 35 live-verified bibliographic entries | **Verified** |

---

## 3. Step-by-Step Reproduction Workflow

### Step 1: Generate All 12 Publication Figures
Run the dedicated figure generator to create 300-DPI publication PNGs and vector PDFs in `paper/ieee-v2/figures/`:
```bash
python scripts/generate_ieee_v2_figures_and_tables.py
```
*Expected Output:*
- `fig01_study_region_grid.{pdf,png}`
- `fig02_satellite_pipeline.{pdf,png}`
- `fig03_model_architectures.{pdf,png}`
- `fig04_climatology_diagnostic.{pdf,png}`
- `fig05_argo_spatial_distribution.{pdf,png}`
- `fig06_depth_rmse_profiles.{pdf,png}`
- `fig07_cross_year_comparison.{pdf,png}`
- `fig08_seed_level_variability.{pdf,png}`
- `fig09_layer_error_decomposition.{pdf,png}`
- `fig10_subbasin_performance.{pdf,png}`
- `fig11_argo_representative_profiles.{pdf,png}`
- `fig12_bootstrap_confidence_intervals.{pdf,png}`

### Step 2: Generate All 11 Machine-Populated LaTeX Tables
Run the table generator to synthesize `.tex` table snippets in `paper/ieee-v2/tables/`:
```bash
python scripts/generate_ieee_v2_tables.py
```
*Expected Output:*
- `tab01_datasets.tex`
- `tab02_evaluation_chronology.tex`
- `tab03_model_architectures.tex`
- `tab04_master_performance.tex`
- `tab05_depth_rmse.tex`
- `tab06_layers_basins.tex`
- `tab07_argo_qc_funnel.tex`
- `tab08_argo_three_way_matrix.tex`
- `tab09_mbb_bootstrap_tests.tex`
- `tab10_argo_float_cluster_bootstrap.tex`
- `tab11_claim_traceability_matrix.tex`

### Step 3: Compile the IEEE Two-Column PDF
Navigate into `paper/ieee-v2/` and compile using `pdflatex` and `bibtex`:
```powershell
Set-Location 'paper/ieee-v2'
& 'C:\Users\ASUS\AppData\Local\Programs\TinyTeX\TinyTeX\bin\windows\pdflatex.exe' -interaction=nonstopmode main.tex
& 'C:\Users\ASUS\AppData\Local\Programs\TinyTeX\TinyTeX\bin\windows\bibtex.exe' main
& 'C:\Users\ASUS\AppData\Local\Programs\TinyTeX\TinyTeX\bin\windows\pdflatex.exe' -interaction=nonstopmode main.tex
& 'C:\Users\ASUS\AppData\Local\Programs\TinyTeX\TinyTeX\bin\windows\pdflatex.exe' -interaction=nonstopmode main.tex
Copy-Item 'main.pdf' -Destination 'manuscript.pdf' -Force
```
*Expected Output:*
- `manuscript.pdf` (14 pages, ~1.2 MB, zero unresolved citations or broken references).

### Step 4: Generate the Synchronized Word Manuscript
Run the document generator to create `paper/ieee-v2/manuscript.docx`:
```bash
python scripts/generate_ieee_v2_docx.py
```
*Expected Output:*
- `manuscript.docx` (~2.4 MB, complete text, embedded 300-DPI figures, and full references).

---

## 4. Verification Checkpoints

To confirm complete reproduction fidelity, check that the resulting metrics match the master benchmarks:
1. **2021 Full Year Unweighted RMSE (Seed 42):**
   - Hybrid D1: $0.8501^\circ\text{C}$
   - Baseline B8: $0.8873^\circ\text{C}$
   - Baseline B10: $0.8921^\circ\text{C}$
   - Baseline B11: $0.8690^\circ\text{C}$
   - Baseline B1: $1.3796^\circ\text{C}$
2. **2021 Full Year Multi-Seed Mean $\pm s$ (Hybrid D1):**
   - $0.8405 \pm 0.0088^\circ\text{C}$ ($N=3$)
3. **2021 Thermocline Pooled RMSE ($50\text{--}200\,\text{m}$):**
   - Baseline B8: $1.3160^\circ\text{C}$
   - Hybrid D1: $1.3627^\circ\text{C}$
4. **2021 Deep Ocean Pooled RMSE ($300\text{--}1,000\,\text{m}$):**
   - Hybrid D1: $0.4679^\circ\text{C}$
   - Baseline B8: $0.6447^\circ\text{C}$
5. **In-Situ TEOS-10 ARGO Point RMSE (2021 Full Year, 34,334 matchups):**
   - Hybrid D1: $0.9507^\circ\text{C}$
   - Baseline B8: $1.0305^\circ\text{C}$
   - GLORYS12V1 (In-sample assimilation): $0.7357^\circ\text{C}$
