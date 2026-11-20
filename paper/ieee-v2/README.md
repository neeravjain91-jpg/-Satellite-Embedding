# IEEE Manuscript V2: Publication Package and Research Repository

**Manuscript Title:** Satellite Embedding-Based Deep Learning for Depth-Wise Subsurface Ocean Temperature Reconstruction in the North Indian Ocean  
**Authors:** [Author Names Withheld for Double-Blind Peer Review]  
**Target Venue:** IEEE Transactions on Geoscience and Remote Sensing (TGRS)  
**Repository Branch:** `paper/ieee-v2`  
**Base Audit Commit:** `f6aec99` (`research/independent-verification`)  
**Remediation Commit:** `f039f7b` (`research/pipeline-remediation`)  
**Adversarial Review Commit:** `5744bde` (`paper/adversarial-review`)  
**Status:** Completed, Independently Audited, and Byte-Verified  

---

## 1. Executive Summary and Scientific Paradigm

This publication package represents the fully remediated and independently audited version of the research manuscript (*IEEE Manuscript V2*). The predecessor manuscript was rejected following an adversarial peer review that discovered an unflagged coordinate serialization defect (CRIT-01), non-harmonized thermodynamic comparisons against in-situ ARGO profiling floats, bibliographic discrepancies, and statistical resampling weaknesses.

Following systematic remediation and independent forensic verification, the corrected pipeline overturns simplistic single-model dominance claims and establishes a rigorous, physically consistent paradigm:
1. **Hybrid D1 is the Leading Overall Candidate**: On the complete 2021 annual temporal-transfer evaluation (365 days, 4,142,750 ocean columns), Hybrid D1 achieves the lowest unweighted 15-depth RMSE ($0.8501^\circ\text{C}$ for Seed 42; 3-seed mean: $0.8405 \pm 0.0088^\circ\text{C}$) and pooled 3D RMSE ($0.9484^\circ\text{C}$), outperforming background climatology ($1.3796^\circ\text{C}$ unweighted; $1.5355^\circ\text{C}$ pooled). Observational validation against 34,334 authentic in-situ ARGO profile-depth matchups across 2,675 vertical profiles and 67 floats confirms Hybrid D1's observational superiority ($0.9507^\circ\text{C}$ point RMSE vs. $1.0305^\circ\text{C}$ for B8).
2. **Baseline B8 is a Thermocline Alternative**: In the dynamic thermocline layer ($50\text{--}200\,\text{m}$), the Spatiotemporal Conv2D–GRU baseline (Baseline B8, 203,791 trainable parameters) consistently outperforms Hybrid D1 ($1.3160^\circ\text{C}$ vs. $1.3627^\circ\text{C}$ on 2021 Full Year; $1.4827^\circ\text{C}$ vs. $1.5204^\circ\text{C}$ on 2020 Test). This occurs because surface altimetry directly tracks first-mode baroclinic pycnocline heave without being damped toward a static reference profile.
3. **Reference Conditioning Prevents Deep Collapse**: Below $300\,\text{m}$ ($300\text{--}500\,\text{m}$), unconditioned surface models experience variance inflation and degrade beyond static climatology ($0.6447^\circ\text{C}$ vs. $0.4878^\circ\text{C}$). Reference conditioning in B10 and Hybrid D1 anchors the deep ocean, stabilizing RMSE to $0.4679^\circ\text{C}$.
4. **Pronounced Sub-Basin Asymmetry**: Hybrid D1 leads in the high-salinity Arabian Sea ($0.9233^\circ\text{C}$ vs. $1.0251^\circ\text{C}$ for B8), while Baseline B8 excels in the river-dominated, barrier-layer Bay of Bengal ($0.8124^\circ\text{C}$ vs. $0.9898^\circ\text{C}$).

---

## 2. Directory Structure and Deliverables

```
paper/ieee-v2/
├── README.md                          # This document
├── REPRODUCIBILITY.md                 # Complete reproduction guide
├── SOURCE_TRACEABILITY.md             # Numerical traceability matrix
├── SCIENTIFIC_LIMITATIONS.md          # Methodological disclosures
├── main.tex                           # Authoritative IEEEtran LaTeX source
├── references.bib                     # 35 live-verified bibliographic entries
├── manuscript.pdf                     # Compiled two-column publication PDF (14 pages)
├── manuscript.docx                    # Synchronized editable Word manuscript
├── figures/                           # 12 figures in both PDF and 300-DPI PNG
│   ├── fig01_study_region_grid.{pdf,png}
│   ├── fig02_satellite_pipeline.{pdf,png}
│   ├── fig03_model_architectures.{pdf,png}
│   ├── fig04_climatology_diagnostic.{pdf,png}
│   ├── fig05_argo_spatial_distribution.{pdf,png}
│   ├── fig06_depth_rmse_profiles.{pdf,png}
│   ├── fig07_cross_year_comparison.{pdf,png}
│   ├── fig08_seed_level_variability.{pdf,png}
│   ├── fig09_layer_error_decomposition.{pdf,png}
│   ├── fig10_subbasin_performance.{pdf,png}
│   ├── fig11_argo_representative_profiles.{pdf,png}
│   └── fig12_bootstrap_confidence_intervals.{pdf,png}
└── tables/                            # 11 machine-verified LaTeX tables
    ├── tab01_datasets.tex
    ├── tab02_evaluation_chronology.tex
    ├── tab03_model_architectures.tex
    ├── tab04_master_performance.tex
    ├── tab05_depth_rmse.tex
    ├── tab06_layers_basins.tex
    ├── tab07_argo_qc_funnel.tex
    ├── tab08_argo_three_way_matrix.tex
    ├── tab09_mbb_bootstrap_tests.tex
    ├── tab10_argo_float_cluster_bootstrap.tex
    └── tab11_claim_traceability_matrix.tex
```

---

## 3. Preservation and Provenance Rules

In strict compliance with audit protocols:
- **Zero Retraining**: No neural network weights or prediction arrays were retrained or modified.
- **Historical Preservation**: The predecessor manuscript (`paper/ieee/*`), adversarial peer review report (`paper/review/*`), remediation reports (`reports/remediation/*`), and independent verification reports (`reports/independent_verification/*`) remain permanently preserved and untouched.
- **Production Code Isolation**: Production `main` (`3b71b08`) is 100% verified untouched.
- **Seed Provenance**: Master performance tables explicitly report **Seed 42** alongside the 3-seed mean and sample standard deviation ($s$, with $N=3$). Seed 42 is never represented as a multi-seed average.
- **Holdout Classification**: The 2021 late-year period (Nov 9–Dec 31, 53 d) is strictly designated as a *"Separately reported late-year evaluation period"* rather than a blind holdout.

---

## 4. Build and Compilation Instructions

### Generating Figures and Tables
```bash
python scripts/generate_ieee_v2_figures_and_tables.py
python scripts/generate_ieee_v2_tables.py
```

### Compiling LaTeX Manuscript (PDF)
```bash
cd paper/ieee-v2
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### Generating Word Manuscript (DOCX)
```bash
python scripts/generate_ieee_v2_docx.py
```
