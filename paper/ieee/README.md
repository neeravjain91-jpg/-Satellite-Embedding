# IEEE Manuscript Publication Package

**Manuscript Title:** *Satellite Embedding-Based Deep Learning for Depth-Wise Subsurface Ocean Temperature Reconstruction in the North Indian Ocean*  
**Project Title:** *Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature*  
**Branch:** `paper/ieee-manuscript` (branched from audited closeout commit `3c4ff813a0f4ff0632fca2c7ea629f8ffbb33731`)  
**Canonical Model:** Certified Baseline B8 (`SpatiotemporalEmbeddingNet`, 203,791 trainable parameters)

---

## Directory Contents

| Path | Description |
| :--- | :--- |
| `main.tex` | Authoritative two-column IEEE (`IEEEtran`) LaTeX manuscript source (Sections I–XII). |
| `references.bib` | Authentic, DOI-verified BibTeX database (23 peer-reviewed articles + 7 official technical dataset/product records). |
| `manuscript.pdf` | Compiled two-column IEEE PDF generated directly from `main.tex` and `references.bib`. |
| `manuscript.docx` | Research-quality editable Word document generated from the exact same audited tables, figures, and manuscript text (LaTeX remains authoritative). |
| `figures/` | 11 publication-quality figures (`fig01`–`fig11`), each saved in vector `.pdf` and 300-DPI `.png`, generated strictly from frozen Zarr arrays, frozen ARGO CSVs, and reconciled audit JSONs. |
| `tables/` | 11 machine-generated LaTeX tables (`tab01`–`tab11`) included directly by `main.tex` with zero manual number transcription. |
| `SOURCE_TRACEABILITY.md` | Complete source-to-manuscript traceability matrix mapping every headline metric, table, and figure to its source file path, SHA-256 checksum, evaluation period, checkpoint identity, metric definition, sample count, and generating script. |
| `REPRODUCIBILITY.md` | Step-by-step instructions to regenerate all figures, tables, PDF, and DOCX from the frozen repository state without retraining any model. |

---

## Pre-Submission Checklist for Authors

1. Insert author names, ORCIDs, institutional affiliations, funding acknowledgments, and correspondence email in the `\author{...}` block of `main.tex`.
2. Confirm journal-specific submission formatting (e.g., IEEE TGRS / IEEE JSTARS / IEEE GRSL page limits and biography requirements).
3. All numerical results, checksums, and references have been independently audited against repository source files; do not edit numeric values manually in `.tex` tables—re-run `scripts/generate_ieee_paper_figures_and_tables.py` if any audited JSON changes.
