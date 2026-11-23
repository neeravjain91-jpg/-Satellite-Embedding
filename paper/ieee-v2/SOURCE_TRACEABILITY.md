# IEEE Manuscript V2: Source Traceability and Evidence Verification

This document establishes 100% numerical and computational traceability for every quantitative claim, table entry, and figure presented in IEEE Manuscript V2.

---

## 1. Traceability Principles

1. **Zero Approximation from Memory**: Every number is read directly from cryptographic machine-readable JSON artifacts synthesized from frozen target Zarr arrays and ARGO CSVs.
2. **Explicit Seed Attribution**: All headline numbers reflect **Seed 42** (the primary evaluated configuration), with multi-seed means and standard deviations ($N=3$) reported in parallel. Seed 42 is never represented as a multi-seed average.
3. **Disambiguation of Observational Comparisons**:
   - **Comparison A**: GLORYS12V1 vs. ARGO (In-sample assimilation-consistency residual).
   - **Comparison B**: ML Models vs. ARGO (Out-of-sample observational truth).
   - **Comparison C**: ML Models vs. GLORYS at ARGO coordinates (Reanalysis fidelity).

---

## 2. Table-to-Source Evidence Mapping

### Table 1: Multi-Sensor Satellite Data Streams and Ocean Reanalysis Targets
- **LaTeX Source:** `paper/ieee-v2/tables/tab01_datasets.tex`
- **Underlying Artifact:** `results/remediation/remediation_manifest.json`
- **Verification Script:** `scripts/generate_ieee_v2_tables.py`

### Table 2: Evaluation Chronology, Partitions, and Methodological Qualifications
- **LaTeX Source:** `paper/ieee-v2/tables/tab02_evaluation_chronology.tex`
- **Underlying Artifacts:**
  - 2020 Training: `data/processed/ml_dataset_full-year_surface.zarr` (Days 0–251, 3,033,576 cols historical / 2,860,200 standardized)
  - 2020 Validation: `data/processed/ml_dataset_full-year_surface.zarr` (Days 259–305, 565,786 cols historical)
  - 2020 Test: `data/processed/ml_dataset_full-year_surface.zarr` (Days 313–365, 601,550 cols, 8,017,734 3D points)
  - 2019 Eval A: `data/processed/real_ml_dataset_2019_evalA_surface.zarr` (Days 0–251, 2,860,433 cols, 38,122,522 3D points)
  - 2021 Eval A: `data/processed/real_ml_dataset_2021_evalA_surface.zarr` (Days 0–251, 2,860,200 cols, 38,122,056 3D points)
  - 2021 Full Year: `data/processed/real_ml_dataset_2021_full_year_surface.zarr` (Days 0–364, 4,142,750 cols, 55,216,470 3D points)
  - 2021 Late-Year: `data/processed/real_ml_dataset_2021_full_year_surface.zarr` (Days 312–364, 601,550 cols, 8,017,734 3D points)

### Table 3: Neural Network Architecture Specifications
- **LaTeX Source:** `paper/ieee-v2/tables/tab03_model_architectures.tex`
- **Underlying Artifacts:**
  - B8 Frozen Checkpoint: `models/checkpoints/b8_frozen_checkpoint.pt` (`c8c6a073...`, 203,791 params, Spatiotemporal Conv2D–GRU)
  - B9 Corrected Checkpoint: `results/remediation/experiments/b9_corr_seed42_checkpoint.pt` (203,791 params)
  - B10 Corrected Checkpoint: `results/remediation/experiments/b10_corr_seed42_checkpoint.pt` (`d7098cc6...`, 203,791 params)
  - B11 Corrected Checkpoint: `results/remediation/experiments/b11_corr_seed42_checkpoint.pt` (203,791 params)
  - Hybrid D1 Composite: Dynamically blends Frozen B8 and Corrected B10 Seed 42 via $\alpha(z) = \sigma((z-35)/15)$

### Table 4: Master Cross-Year Performance Matrix
- **LaTeX Source:** `paper/ieee-v2/tables/tab04_master_performance.tex`
- **Underlying Artifact:** `results/final_reconciliation/all_horizon_metrics.json`
- **Traceable Headline Values (Seed 42 / 3-Seed Mean $\pm s$):**
  - **2020 Test (53 d):**
    - B1 Climatology: Unw. RMSE = $1.2582^\circ\text{C}$, Pooled RMSE = $1.4522^\circ\text{C}$
    - Baseline B8: Unw. RMSE = $0.9796^\circ\text{C}$, Pooled RMSE = $1.0642^\circ\text{C}$
    - Baseline B9: Unw. RMSE = $0.8671^\circ\text{C}$ [$0.8663 \pm 0.0050^\circ\text{C}$], Pooled RMSE = $0.9482^\circ\text{C}$
    - Baseline B10: Unw. RMSE = $0.8672^\circ\text{C}$ [$0.8660 \pm 0.0047^\circ\text{C}$], Pooled RMSE = $0.9482^\circ\text{C}$
    - Hybrid D1: Unw. RMSE = **$0.7927^\circ\text{C}$** [**$0.8005 \pm 0.0077^\circ\text{C}$**], Pooled RMSE = **$0.8882^\circ\text{C}$**
    - Baseline B11: Unw. RMSE = $0.8015^\circ\text{C}$ [$0.8019 \pm 0.0048^\circ\text{C}$], Pooled RMSE = $0.9066^\circ\text{C}$
  - **2019 Eval A (252 d):**
    - B1 Climatology: Unw. RMSE = $1.2589^\circ\text{C}$, Pooled RMSE = $1.3938^\circ\text{C}$
    - Baseline B8: Unw. RMSE = $0.8484^\circ\text{C}$, Pooled RMSE = $0.9022^\circ\text{C}$
    - Baseline B9: Unw. RMSE = $0.7994^\circ\text{C}$ [$0.7849 \pm 0.0139^\circ\text{C}$], Pooled RMSE = $0.8789^\circ\text{C}$
    - Baseline B10: Unw. RMSE = $0.7990^\circ\text{C}$ [$0.7849 \pm 0.0137^\circ\text{C}$], Pooled RMSE = $0.8781^\circ\text{C}$
    - Hybrid D1: Unw. RMSE = **$0.7683^\circ\text{C}$** [**$0.7534 \pm 0.0141^\circ\text{C}$**], Pooled RMSE = **$0.8542^\circ\text{C}$**
    - Baseline B11: Unw. RMSE = $0.7772^\circ\text{C}$ [$0.7671 \pm 0.0090^\circ\text{C}$], Pooled RMSE = $0.8678^\circ\text{C}$
  - **2021 Eval A (252 d):**
    - B1 Climatology: Unw. RMSE = $1.3646^\circ\text{C}$, Pooled RMSE = $1.5106^\circ\text{C}$
    - Baseline B8: Unw. RMSE = $0.8151^\circ\text{C}$, Pooled RMSE = $0.8655^\circ\text{C}$
    - Baseline B9: Unw. RMSE = $0.8328^\circ\text{C}$ [$0.8195 \pm 0.0116^\circ\text{C}$], Pooled RMSE = $0.9113^\circ\text{C}$
    - Baseline B10: Unw. RMSE = $0.8311^\circ\text{C}$ [$0.8194 \pm 0.0103^\circ\text{C}$], Pooled RMSE = $0.9090^\circ\text{C}$
    - Hybrid D1: Unw. RMSE = **$0.7968^\circ\text{C}$** [**$0.7843 \pm 0.0109^\circ\text{C}$**], Pooled RMSE = **$0.8827^\circ\text{C}$**
    - Baseline B11: Unw. RMSE = $0.8102^\circ\text{C}$ [$0.7985 \pm 0.0113^\circ\text{C}$], Pooled RMSE = $0.9056^\circ\text{C}$
  - **2021 Full Year (365 d) [Authoritative Temporal-Transfer]:**
    - B1 Climatology: Unw. RMSE = $1.3796^\circ\text{C}$, Pooled RMSE = $1.5355^\circ\text{C}$
    - Baseline B8: Unw. RMSE = $0.8873^\circ\text{C}$, Pooled RMSE = $0.9521^\circ\text{C}$
    - Baseline B9: Unw. RMSE = $0.8936^\circ\text{C}$ [$0.8810 \pm 0.0114^\circ\text{C}$], Pooled RMSE = $0.9822^\circ\text{C}$
    - Baseline B10: Unw. RMSE = $0.8921^\circ\text{C}$ [$0.8809 \pm 0.0104^\circ\text{C}$], Pooled RMSE = $0.9802^\circ\text{C}$
    - Hybrid D1: Unw. RMSE = **$0.8501^\circ\text{C}$** [**$0.8405 \pm 0.0088^\circ\text{C}$**], Pooled RMSE = **$0.9484^\circ\text{C}$**
    - Baseline B11: Unw. RMSE = $0.8690^\circ\text{C}$ [$0.8522 \pm 0.0151^\circ\text{C}$], Pooled RMSE = $0.9789^\circ\text{C}$
  - **2021 Late-Year (53 d):**
    - B1 Climatology: Unw. RMSE = $1.4102^\circ\text{C}$, Pooled RMSE = $1.6807^\circ\text{C}$
    - Baseline B8: Unw. RMSE = $1.0100^\circ\text{C}$, Pooled RMSE = $1.1185^\circ\text{C}$
    - Baseline B9: Unw. RMSE = $1.0223^\circ\text{C}$ [$1.0160 \pm 0.0125^\circ\text{C}$], Pooled RMSE = $1.1521^\circ\text{C}$
    - Baseline B10: Unw. RMSE = $1.0214^\circ\text{C}$ [$1.0157 \pm 0.0122^\circ\text{C}$], Pooled RMSE = $1.1512^\circ\text{C}$
    - Hybrid D1: Unw. RMSE = **$0.9638^\circ\text{C}$** [**$0.9654 \pm 0.0097^\circ\text{C}$**], Pooled RMSE = **$1.1133^\circ\text{C}$**
    - Baseline B11: Unw. RMSE = $0.9946^\circ\text{C}$ [$0.9593 \pm 0.0305^\circ\text{C}$], Pooled RMSE = $1.1584^\circ\text{C}$

### Table 5: Vertical Depth-Wise RMSE Breakdown (15 Depths)
- **LaTeX Source:** `paper/ieee-v2/tables/tab05_depth_rmse.tex`
- **Underlying Artifact:** `results/independent_verification/master_metrics_reproduction.json` (`per_depth` dictionary)

### Table 6: Layer Stratification and Sub-Basin Performance
- **LaTeX Source:** `paper/ieee-v2/tables/tab06_layers_basins.tex`
- **Underlying Artifact:** `results/independent_verification/master_metrics_reproduction.json` (`layers` and `basins_77_5E` dictionaries)

### Table 7: ARGO QC Selection Funnel
- **LaTeX Source:** `paper/ieee-v2/tables/tab07_argo_qc_funnel.tex`
- **Underlying Artifacts:**
  - 2021 Full Year Funnel: `results/remediation/argo_physical_validation.json` (`funnel` object)
  - 2019 Eval A Funnel: `results/remediation/argo_physical_validation.json` (`funnel` object)
  - Hydrostatic Pressure Reconciliation: `results/independent_verification/argo_thermodynamic_check.json` (35,521 records)

### Table 8: Three-Way Separated ARGO Observational Evaluation Matrix
- **LaTeX Source:** `paper/ieee-v2/tables/tab08_argo_three_way_matrix.tex`
- **Underlying Artifact:** `results/independent_verification/argo_comparison_matrix.json`

### Table 9: Circular Moving-Block Bootstrap Hypothesis Tests
- **LaTeX Source:** `paper/ieee-v2/tables/tab09_mbb_bootstrap_tests.tex`
- **Underlying Artifact:** `results/remediation/bootstrap_corrected_results.json` (`glorys_circular_mbb_tests` array)

### Table 10: Float-Clustered In-Situ ARGO Bootstrap Tests
- **LaTeX Source:** `paper/ieee-v2/tables/tab10_argo_float_cluster_bootstrap.tex`
- **Underlying Artifact:** `results/remediation/bootstrap_corrected_results.json` (`argo_cluster_bootstrap_tests` array)

### Table 11: Claim-Evidence Traceability Matrix
- **LaTeX Source:** `paper/ieee-v2/tables/tab11_claim_traceability_matrix.tex`

---

## 3. Figure-to-Source Evidence Mapping

| Figure ID | File Name | Primary Source Artifact | Description |
|:---|:---|:---|:---|
| Fig. 1 | `fig01_study_region_grid` | `data/processed/ml_dataset_full-year_target.zarr` | Ocean mask and $77.5^\circ\text{E}$ boundary |
| Fig. 2 | `fig02_satellite_pipeline` | Pipeline architecture specification | Full workflow with CRIT-01 callout |
| Fig. 3 | `fig03_model_architectures` | Checkpoint architectures (`models/` & `remediation/`) | Detailed schematic of B8, B10, Hybrid D1 |
| Fig. 4 | `fig04_climatology_diagnostic` | `results/independent_verification/climatology_check.json` | CRIT-01 defect vs. bijective fix |
| Fig. 5 | `fig05_argo_spatial_distribution` | `argo_teos10_collocated_2021_full_year_strict_qc.csv` | Spatial scatter of 2,675 profiles & 67 floats |
| Fig. 6 | `fig06_depth_rmse_profiles` | `master_metrics_reproduction.json` (`per_depth`) | 15-depth vertical RMSE profiles |
| Fig. 7 | `fig07_cross_year_comparison` | `master_metrics_reproduction.json` (`horizons`) | 5-horizon unweighted & pooled RMSE |
| Fig. 8 | `fig08_seed_level_variability` | `corrected_four_model_metrics.json` (`multi_seed_summaries`) | Seeds 42, 123, 456, mean $\pm s$ |
| Fig. 9 | `fig09_layer_error_decomposition` | `master_metrics_reproduction.json` (`layers`) | Surface, thermocline, deep ocean bars |
| Fig. 10 | `fig10_subbasin_performance` | `master_metrics_reproduction.json` (`basins_77_5E`) | Arabian Sea vs. Bay of Bengal breakdown |
| Fig. 11 | `fig11_argo_representative_profiles` | `argo_teos10_collocated_2021_full_year_strict_qc.csv` | Objective median-RMSE profiles (Floats 2902277, 2902680) |
| Fig. 12 | `fig12_bootstrap_confidence_intervals` | `bootstrap_corrected_results.json` | 95% CIs for MBB & float-clustered tests |
