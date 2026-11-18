# Source-to-Manuscript Traceability Matrix

**Manuscript:** *Satellite Embedding-Based Deep Learning for Depth-Wise Subsurface Ocean Temperature Reconstruction in the North Indian Ocean*  
**Base Closeout Commit:** `3c4ff813a0f4ff0632fca2c7ea629f8ffbb33731`  
**Audit Manifest Chain:** v1 `results/audit/metric_reconciliation_manifest.json` (`2ca4a4ef...651bea2`) -> v2 `results/audit/metric_reconciliation_manifest_v2.json` (`1fa2a4fa...77466d0`)

Every headline metric, table, and figure in `paper/ieee/main.tex` traces directly to a frozen source artifact, verified SHA-256 checksum, explicit checkpoint identity, mathematical metric definition, valid sample count, and reproducible generating script.

---

## 1. Frozen Checkpoint and Prediction-Array Provenance Registry

| Artifact Role | Repository Path | SHA-256 Checksum | Evaluation Scope |
| :--- | :--- | :--- | :--- |
| Historical Certified B8 Benchmark (unpersisted weights) | `results/B8.json` | `9030942e3bc677be1bd4d3b0df707833f565a544ae69591dc9cb32a40fc707dd` | Historical 2020 Test benchmark (`0.9800 °C`, preserved untouched; not persisted as `.pt`/`.npy`) |
| **Persisted Canonical B8 Checkpoint** | `results/exploratory/b8_checkpoint.pt` | `c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30` | **All persisted B8 evaluations**: 2020 Test, 2019 Eval A, 2021 Eval A, 2021 Full Year, and all ARGO matchups |
| Frozen B10 Checkpoint (`Exp_C`) | `results/exploratory/b10_checkpoint.pt` | `70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576` | All B10 evaluations (2020, 2019, 2021, ARGO) and Hybrid D1 component |
| Frozen B11 Checkpoint (`direct_split`) | `results/exploratory/b11_checkpoint.pt` | `4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3` | All B11 evaluations (2020, 2019, 2021, ARGO) |
| Locked Hybrid D1 Blending Config | `results/exploratory/hybrid_d1_locked_config.json` | `46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63` | Depth-wise blend of B8 & B10 (verified max diff `3.05e-6 °C`) |
| 2020 Training-Period Reference Field | `results/exploratory/b9_train_climatology.npz` | `8233d6821a92898f4c9d28981b0738e61715852957eb81825db4595d680268f2` | 2020 Days 0–252 GLORYS spatial-depth mean used by B10, Hybrid D1, B11 |
| Training-Only Feature Scaler | `data/metadata/tabular_scaler_stats.json` | `b8e8d63e1891a5d05c98e0540d5fd57a134d8dcfacf468896e28d401336a1199` | Z-score parameters fit strictly on 2020 Train Days 0–252 |
| 2020 Test Predictions — B8 | `results/exploratory/b8_test_predictions.npy` | `980f9c00f9f0bb05d02e44455a988cab7dd311c2aab03abf92d082b80b1060bd` | 2020 Test (53 d; 601,550 cols; 8,017,734 valid targets) |
| 2020 Test Predictions — B10 | `results/exploratory/b10_test_predictions.npy` | `804848cf343d380a8b7ec5a27187146022d5ec729d95c89a2fc85f75ef18d167` | 2020 Test (53 d; 601,550 cols; 8,017,734 valid targets) |
| 2020 Test Predictions — Hybrid D1 | `results/exploratory/hybrid_candidate_d1_test_predictions.npy` | `1128c3cfc0ac2d6ad80e2085c6285f02930a0a9d8d9adc3b6f86657576e0efd9` | 2020 Test (53 d; 601,550 cols; 8,017,734 valid targets) |
| 2020 Test Predictions — B11 | `results/exploratory/b11_test_predictions.npy` | `9b744dd6d96d1b4de8ab63f146b67cc1f45488dfd5c8b696ef2c407ede1cab59` | 2020 Test (53 d; 601,550 cols; 8,017,734 valid targets) |
| 2019 Eval A Predictions — B8 | `results/2019/predictions/b8_evaluation_a_predictions.npy` | `ce9ad57da7184971d204b43624c3af77746647ee49fd820ad454da9e568abb95` | 2019 Eval A (252 d; 2,860,433 cols; 38,122,522 valid targets) |
| 2019 Eval A Predictions — B10 | `results/2019/predictions/b10_evaluation_a_predictions.npy` | `b33c115faea5815546d4e51bf8c8d4a9662b239b38e1021a2e6f3cd1f2cd17f8` | 2019 Eval A (252 d; 2,860,433 cols; 38,122,522 valid targets) |
| 2019 Eval A Predictions — Hybrid D1 | `results/2019/predictions/hybrid_d1_evaluation_a_predictions.npy` | `b1815608cd5e051267ef7005bf2d96bb1c430f44d67c439ab0e11b2062c7b678` | 2019 Eval A (252 d; 2,860,433 cols; 38,122,522 valid targets) |
| 2019 Eval A Predictions — B11 | `results/2019/predictions/b11_evaluation_a_predictions.npy` | `31c7c9abff1af310c1bfc5a893fa3cc0d134ef5e4a91b88d9fbea6fa3e8e4452` | 2019 Eval A (252 d; 2,860,433 cols; 38,122,522 valid targets) |
| 2021 Eval A Predictions — B8 | `results/2021/predictions/b8_evaluation_a_predictions.npy` | `0c48bf816f8b61c0b2d20f147c82dc2a3e967696c1d50e8b631644736ee21f91` | 2021 Eval A (252 d; 2,860,200 cols; 38,122,056 valid targets) |
| 2021 Eval A Predictions — B10 | `results/2021/predictions/b10_evaluation_a_predictions.npy` | `143b273e1f3293fd64a5c3d2991b18a2a7d7e97543d69f71491c25039ebe054f` | 2021 Eval A (252 d; 2,860,200 cols; 38,122,056 valid targets) |
| 2021 Eval A Predictions — Hybrid D1 | `results/2021/predictions/hybrid_d1_evaluation_a_predictions.npy` | `d599a9a54de713a3fd6e8992deeae1593a248cffaaad645fa708276de92bfda2` | 2021 Eval A (252 d; 2,860,200 cols; 38,122,056 valid targets) |
| 2021 Eval A Predictions — B11 | `results/2021/predictions/b11_evaluation_a_predictions.npy` | `2782f0df5318867f8f81136ce539b0f38e3b25fad1e28eb9d93c46c80d420983` | 2021 Eval A (252 d; 2,860,200 cols; 38,122,056 valid targets) |
| 2021 Full Year Predictions — B8 | `results/2021/predictions/b8_evaluation_b_predictions.npy` | `04ee9ee6a88d036b85ce19de924ec2a12493f110fe53dfbb5cd662a9614e6932` | 2021 Full Year (365 d; 4,142,750 cols; 55,216,470 valid targets) |
| 2021 Full Year Predictions — B10 | `results/2021/predictions/b10_evaluation_b_predictions.npy` | `68a45a4e9d2597ab5c64d4244bee13d0375b448e7967e06ce494d431f44140f8` | 2021 Full Year (365 d; 4,142,750 cols; 55,216,470 valid targets) |
| 2021 Full Year Predictions — Hybrid D1 | `results/2021/predictions/hybrid_d1_evaluation_b_predictions.npy` | `38e7c389d2b832625ba52d43b3f41d44bf36518fb7b71ffd79e1c87dc2728a87` | 2021 Full Year (365 d; 4,142,750 cols; 55,216,470 valid targets) |
| 2021 Full Year Predictions — B11 | `results/2021/predictions/b11_evaluation_b_predictions.npy` | `3469fdb0ea0f46bcfcc45b02e382e113e55fc2da5b00be225e3a70a5a13cb76c` | 2021 Full Year (365 d; 4,142,750 cols; 55,216,470 valid targets) |
| 2021 Full-Year ARGO Prefiltered CSV | `data/raw/argo/argo_profiles_2021-01-01_2021-12-31.csv` | `cdec4bc6fb4bf9c064703456410bd5bf1b418cb534f26a2a27764fec6a51e869` | Stage 2 ARGO (`1,415,101` rows; `temp_qc in {1,2}`) |
| 2021 Full-Year Collocated ARGO CSV | `data/processed/argo_collocated_predictions_2021_full_year_complete.csv` | `0047e3655f1662c3835cea9c6064780c7afa4c04a6d9366dd9fa651aa5fc0e0c` | Stage 5 ARGO (`49,033` matchups, `3,825` profiles, `90` floats) |
| 2021 Eval A Collocated ARGO CSV | `data/processed/argo_collocated_predictions_2021_evalA_complete.csv` | `0387047a4d947e46688cda930d1f85e08fe50c4add81baa432469dbe2b8f039c` | Stage 5 ARGO (`34,423` matchups, `2,689` profiles, `90` floats) |
| 2019 Eval A Collocated ARGO CSV | `data/processed/argo_collocated_predictions_2019_evalA_complete.csv` | `1ed63398ab510d252e5228f4a57c137ffe1dfc16048f660ff35dec503a2eb734` | Stage 5 ARGO (`37,700` matchups, `2,880` profiles, `125` floats) |

---

## 2. Headline Metric & Table Traceability Matrix

| Manuscript Item | Source Artifact Path | Source SHA-256 (Prefix) | Evaluation Period | Model / Checkpoint | Metric Definition | Valid Sample Count | Generating Script |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Table I** (`tab01_datasets.tex`) | `data/metadata/copernicus_metadata.json`, `scripts/download_*.py`, `preprocessing/*.py` | Repo-tracked metadata | 2019–2021 | N/A (Data spec) | Native/canonical grids, variables, DOIs | 7 predictors + 1 target + ARGO | `generate_ieee_paper_figures_and_tables.py` |
| **Table II** (`tab02_splits_and_chronology.tex`) | `data/metadata/tabular_scaler_stats.json`, `reconciled_four_model_depth_metrics.json`, 2020 Zarrs | `b8e8d63e...`, Zarr store | 2020, 2019 Eval A, 2021 Eval A, 2021 Full | N/A (Splits) | Chronological days, ocean cols, 4-way valid 3D targets | Train 38,266,227; Val 7,261,248; Test 8,017,734; 2019 38,122,522; 2021A 38,122,056; 2021B 55,216,470 | `generate_ieee_paper_figures_and_tables.py` |
| **Table III** (`tab03_model_comparison.tex`) | `models/baselines.py`, `b10_depth_aware.py`, `b11_dual_branch.py`, `certified_b8_metric_reconciliation.json`, `hybrid_d1_locked_config.json` | `ca3630d0...`, `46842dd3...` | 2020 Training & Audit | B8 hist vs persisted (`c8c6a073`), B10 (`70c5d0ca`), Hyb D1, B11 (`4108ec6b`) | Parameter counts (PyTorch exact), objectives, ref-field dependency | 203,791 params (B8, B10, B11); 407,582 (Hyb D1) | `generate_ieee_paper_figures_and_tables.py` |
| **Table IV** (`tab04_master_performance.tex`) | `results/audit/reconciled_four_model_depth_metrics.json`, `certified_b8_metric_reconciliation.json` | `ca3630d0...` | 2020 Test, 2019 Eval A, 2021 Eval A, 2021 Full | All 4 persisted checkpoints | Unw. 15-depth RMSE (`0.979638` exact persisted B8), Pooled 3D RMSE, MAE, Bias | 8,017,734 / 38,122,522 / 38,122,056 / 55,216,470 | `generate_audit_reconciliation_artifacts.py` -> `generate_ieee_paper_figures_and_tables.py` |
| **Table V** (`tab05_depth_rmse_15levels.tex`) | `results/audit/reconciled_four_model_depth_metrics.json` | Commit `578ee8f` | 2020 Test, 2019 Eval A, 2021 Full | All 4 persisted checkpoints | Per-depth $\text{RMSE}_d$ at all 15 canonical levels `0..1000 m` | 601,550 / 2,860,433 / 4,142,750 cols | `generate_ieee_paper_figures_and_tables.py` |
| **Table VI** (`tab06_layer_and_basin.tex`) | `results/audit/reconciled_four_model_depth_metrics.json` | Commit `578ee8f` | All 4 GLORYS horizons | All 4 persisted checkpoints | Layer pooled RMSE (0–30, 50–200, 300–1000 m) & Basin pooled RMSE (AS, BoB) | Full 4-way valid targets per layer/basin | `generate_ieee_paper_figures_and_tables.py` |
| **Table VII** (`tab07_argo_qc_funnel.tex`) | `results/audit/argo_qc_flag_distribution.json` | `84ae6300...` | 2021 Full Year (Live ERDDAP + disk CSV) | ARGO observational archive | Unfiltered QC flag counts (`temp`, `pres`, `pos`, `time`) & 5-stage funnel | Stage 1: 1,452,380 -> Stage 5: 49,033 (90 floats, 3,825 profiles) | `audit_argo_unfiltered_qc.py` -> `generate_ieee_paper_figures_and_tables.py` |
| **Table VIII** (`tab08_argo_three_comparisons.tex`) | `results/audit/reconciled_argo_validation.json`, `b8_glorys_argo_metric_reconciliation.json`, `argo_collocated_predictions_2021_full_year_complete.csv` | `b83110e2...`, `0047e365...` | 2021 Full Year + 2019 Eval A | GLORYS12V1 & 4 frozen ML checkpoints | Strictly separated: (A) GLORYS vs ARGO (`0.7520`), (B) ML vs ARGO (`1.0751`), (C) ML vs GLORYS at ARGO (`0.9401`) at point/profile/float levels | 2021: 49,033 (3,825 prof, 90 flt); 2019: 37,700 (2,880 prof, 125 flt) | `generate_audit_closeout_artifacts.py` -> `generate_ieee_paper_figures_and_tables.py` |
| **Table IX** (`tab09_bootstrap_glorys_blocks.tex`) | `results/audit/bootstrap_complete_comparison.json` | `172afa57...` | All 4 GLORYS horizons | All 4 persisted checkpoints | Paired 3-, 7-, 14-day block bootstrap ($B=1{,}000$, seed 42), finite-sample $p_{\text{one}}, p_{\text{two}}$, centered null | 18/8/4 (2020), 84/36/18 (2019/2021A), 122/53/27 (2021B) blocks | `generate_audit_closeout_artifacts.py` -> `generate_ieee_paper_figures_and_tables.py` |
| **Table X** (`tab10_bootstrap_argo_clusters.tex`) | `results/audit/bootstrap_complete_comparison.json` | `172afa57...` | 2021 Full, 2021 Eval A, 2019 Eval A | GLORYS & 4 frozen ML checkpoints | Paired profile-clustered & float-clustered bootstrap ($B=1{,}000$, seed 42), strictly separated | Profiles: 3,825 / 2,689 / 2,880; Floats: 90 / 90 / 125 | `generate_audit_closeout_artifacts.py` -> `generate_ieee_paper_figures_and_tables.py` |
| **Table XI** (`tab11_claim_evidence_matrix.tex`) | `results/audit/final_claim_evidence_matrix.json` | `47bac634...` | All evaluated horizons | All models | Epistemic classification (`Directly demonstrated`, `Supported interpretation`, `Hypothesis requiring testing`, `Unsupported`) | 6 core claims (`C1`–`C6`) | `generate_audit_closeout_artifacts.py` -> `generate_ieee_paper_figures_and_tables.py` |

---

## 3. Figure Traceability Matrix (All 11 Mandatory Figures)

| Fig. | File Stem (`paper/ieee/figures/`) | Source Artifact(s) | Evaluation Period / Scope | Generating Script |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `fig01_study_region.{pdf,png}` | `data/processed/ml_dataset_full-year_target.zarr` (`geographic_ocean_mask`, `depth_valid_mask`) | Canonical North Indian Ocean grid (`101 × 241`, `0.25°`) | `generate_ieee_paper_figures_and_tables.py` |
| **2** | `fig02_pipeline.{pdf,png}` | `preprocessing/*.py`, `models/baselines.py`, `data/metadata/copernicus_metadata.json` | End-to-end architecture & evaluation workflow | `generate_ieee_paper_figures_and_tables.py` |
| **3** | `fig03_b8_architecture.{pdf,png}` | `models/baselines.py` (`SpatiotemporalEmbeddingNet`, verified PyTorch param counts) | Canonical B8 (`203,791` trainable parameters) | `generate_ieee_paper_figures_and_tables.py` |
| **4** | `fig04_argo_spatial_distribution.{pdf,png}` | `data/processed/argo_collocated_predictions_2021_full_year_complete.csv` (`0047e365...`) + Zarr mask | 2021 Full Year (`49,033` matchups, `3,825` profiles, `90` floats) | `generate_ieee_paper_figures_and_tables.py` |
| **5** | `fig05_vertical_profiles.{pdf,png}` | `data/processed/argo_collocated_predictions_2021_full_year_complete.csv` (`0047e365...`) | 2021 Full Year basin means & representative 14-level profile | `generate_ieee_paper_figures_and_tables.py` |
| **6** | `fig06_rmse_vs_depth.{pdf,png}` | `results/audit/reconciled_four_model_depth_metrics.json` | All 15 depths across 2020 Test, 2019 Eval A, 2021 Eval A, 2021 Full | `generate_ieee_paper_figures_and_tables.py` |
| **7** | `fig07_cross_year_comparison.{pdf,png}` | `results/audit/reconciled_master_performance_matrix.json`, `certified_b8_metric_reconciliation.json` | All 4 GLORYS horizons (unweighted & pooled RMSE) | `generate_ieee_paper_figures_and_tables.py` |
| **8** | `fig08_layer_error_comparison.{pdf,png}` | `results/audit/reconciled_four_model_depth_metrics.json` | Surface / Thermocline / Deep across 2020, 2019 Eval A, 2021 Full | `generate_ieee_paper_figures_and_tables.py` |
| **9** | `fig09_argo_performance_comparison.{pdf,png}` | `argo_collocated_predictions_2021_full_year_complete.csv`, `b8_glorys_argo_metric_reconciliation.json` | 2021 Full Year ARGO (vs ARGO & vs GLORYS at ARGO separated) | `generate_ieee_paper_figures_and_tables.py` |
| **10** | `fig10_bootstrap_ci.{pdf,png}` | `results/audit/bootstrap_complete_comparison.json` (`172afa57...`) | All 5 bootstrap schemes (`B=1,000`, `seed=42`) strictly separated | `generate_ieee_paper_figures_and_tables.py` |
| **11** | `fig11_argo_qc_funnel.{pdf,png}` | `results/audit/argo_qc_flag_distribution.json` (`84ae6300...`) | 2021 Full Year live ERDDAP (`1,452,380`) -> matchups (`49,033`) | `generate_ieee_paper_figures_and_tables.py` |
