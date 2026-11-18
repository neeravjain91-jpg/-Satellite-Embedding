# Reproducibility Guide — IEEE Manuscript Package

This document specifies how to reproduce every figure, LaTeX table, compiled IEEE PDF, and optional editable DOCX in `paper/ieee/` strictly from frozen repository artifacts on branch `paper/ieee-manuscript` **without retraining any neural network or modifying any frozen dataset, checkpoint, or historical audit file**.

---

## 1. Environment Requirements

- **Python:** 3.11+ with `numpy`, `pandas`, `scipy`, `xarray`, `zarr`, `torch`, `matplotlib`, `python-docx`, and `pymupdf` (`fitz`).
- **LaTeX:** Standard TeX Live / TinyTeX / MiKTeX distribution providing `pdflatex`, `bibtex`, `IEEEtran.cls`, `IEEEtran.bst`, `booktabs`, `graphicx`, `amsmath`, `amssymb`, `cite`, and `hyperref`.

---

## 2. Frozen Input Prerequisites (Read-Only)

All figures and tables read exclusively from the following audited, immutable repository files:

1. `results/audit/reconciled_master_performance_matrix.json`
2. `results/audit/reconciled_four_model_depth_metrics.json`
3. `results/audit/reconciled_argo_validation.json`
4. `results/audit/certified_b8_metric_reconciliation.json`
5. `results/audit/argo_qc_flag_distribution.json`
6. `results/audit/b8_glorys_argo_metric_reconciliation.json`
7. `results/audit/bootstrap_complete_comparison.json`
8. `results/audit/final_claim_evidence_matrix.json`
9. `results/exploratory/hybrid_d1_locked_config.json`
10. `data/metadata/tabular_scaler_stats.json`
11. `data/processed/ml_dataset_full-year_surface.zarr` and `data/processed/ml_dataset_full-year_target.zarr` (canonical ocean and bathymetry masks)
12. `data/processed/argo_collocated_predictions_2021_full_year_complete.csv` (49,033 deduplicated 2021 ARGO matchups)

Exact SHA-256 digests of all frozen checkpoints, prediction arrays, and JSON deliverables are cataloged in `SOURCE_TRACEABILITY.md` and `results/audit/metric_reconciliation_manifest_v2.json`.

---

## 3. Regenerating All 11 Figures and 11 LaTeX Tables

From the repository root (`C:\Users\ASUS\Downloads\code`):

```bash
python scripts/generate_ieee_paper_figures_and_tables.py
```

This read-only script writes:
- `paper/ieee/figures/fig01_study_region.{pdf,png}` through `fig11_argo_qc_funnel.{pdf,png}`
- `paper/ieee/tables/tab01_datasets.tex` through `tab11_claim_evidence_matrix.tex`

---

## 4. Compiling the Authoritative Two-Column IEEE PDF

From `paper/ieee/`:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
cp main.pdf manuscript.pdf
```

(On Windows PowerShell with TinyTeX installed under `$env:LOCALAPPDATA\Programs\TinyTeX`, prepend its `bin\windows` directory to `PATH` before invoking `pdflatex` and `bibtex`.)

---

## 5. Regenerating the Editable DOCX Copy

From the repository root:

```bash
python scripts/generate_ieee_paper_docx.py
```

This generates `paper/ieee/manuscript.docx` embedding the exact 300-DPI figures and machine-verified numerical tables. The LaTeX build (`main.tex` -> `manuscript.pdf`) remains authoritative.

---

## 6. Verification of Zero Mutation

Confirm that no frozen checkpoints, prediction arrays, datasets, historical audit reports, or `main` (`3b71b08`) were altered:

```bash
git rev-parse main
git diff 3c4ff81 -- results/ reports/ data/ models/ preprocessing/
```

The second command must produce empty output.
