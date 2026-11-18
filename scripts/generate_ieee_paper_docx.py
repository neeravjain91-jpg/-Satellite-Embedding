"""
scripts/generate_ieee_paper_docx.py

Generates an editable research-quality Word manuscript (paper/ieee/manuscript.docx)
synchronized with the authoritative IEEE LaTeX manuscript (paper/ieee/main.tex),
embedding all 11 verified 300-DPI figures and machine-populated numerical tables
directly from the reconciled audit JSON artifacts.

The LaTeX version (paper/ieee/main.tex -> paper/ieee/manuscript.pdf) remains authoritative.
"""

import os
import json
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAPER_DIR = os.path.join(REPO_ROOT, "paper", "ieee")
FIG_DIR = os.path.join(PAPER_DIR, "figures")
OUT_DOCX = os.path.join(PAPER_DIR, "manuscript.docx")


def load_json(rel):
    with open(os.path.join(REPO_ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def add_heading_styled(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Times New Roman"
        run.font.color.rgb = RGBColor(0x11, 0x22, 0x44)
    return h


def add_body(doc, text, bold_prefix=None, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(10.5)
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    return p


def add_figure(doc, filename, caption, width_in=6.3):
    path = os.path.join(FIG_DIR, filename)
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    run = p_img.add_run()
    run.add_picture(path, width=Inches(width_in))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(9.0)
    rc.italic = True


def add_table(doc, title, headers, rows):
    p_t = doc.add_paragraph()
    p_t.paragraph_format.space_before = Pt(6)
    p_t.paragraph_format.space_after = Pt(2)
    rt = p_t.add_run(title)
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(9.5)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Light Shading Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(8.5)

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(8.2)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def main():
    d_depth = load_json("results/audit/reconciled_four_model_depth_metrics.json")
    d_argo = load_json("results/audit/reconciled_argo_validation.json")
    d_qc = load_json("results/audit/argo_qc_flag_distribution.json")
    d_b8gl = load_json("results/audit/b8_glorys_argo_metric_reconciliation.json")
    d_boot = load_json("results/audit/bootstrap_complete_comparison.json")
    df_argo_2021 = pd.read_csv(
        os.path.join(REPO_ROOT, "data/processed/argo_collocated_predictions_2021_full_year_complete.csv")
    )

    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(0.85)
        s.right_margin = Inches(0.85)

    # Title block
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_t = p_title.add_run(
        "Satellite Embedding-Based Deep Learning for Depth-Wise Subsurface Ocean Temperature Reconstruction in the North Indian Ocean"
    )
    r_t.bold = True
    r_t.font.name = "Times New Roman"
    r_t.font.size = Pt(15)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_s = p_sub.add_run(
        "Project Title: Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature\n"
        "Editable Companion Manuscript (Authoritative Source: paper/ieee/main.tex -> paper/ieee/manuscript.pdf)"
    )
    r_s.italic = True
    r_s.font.name = "Times New Roman"
    r_s.font.size = Pt(9.5)

    # Abstract & Index Terms
    add_heading_styled(doc, "Abstract", level=1)
    add_body(
        doc,
        "Reconstructing the vertical thermal structure of the upper 1,000 m of the ocean from satellite-observable surface fields "
        "remains a central challenge in satellite oceanography because direct in-situ subsurface sampling is sparse in space and time. "
        "This study evaluates a satellite embedding-based deep learning framework for daily, depth-wise reconstruction of subsurface "
        "ocean potential temperature across the North Indian Ocean (5–30°N, 45–105°E; 0.25° grid, 101×241 cells) at 15 canonical depths "
        "from 0 to 1,000 m. Seven daily Level-4 satellite predictor channels—OSTIA SST, Copernicus multi-observation SSS, DUACS SLA, "
        "OSCAR zonal and meridional currents, and CCMP daily-averaged winds—are assembled into causal 5-day × 3×3 spatiotemporal cubes "
        "and encoded by a 203,791-parameter Conv2D–GRU network (Baseline B8) trained with masked MSE against GLORYS12V1 over calendar "
        "days 0–252 of 2020. Frozen B8 is compared against three exploratory models anchored to a 2020 training-period reference field "
        "(B10, Hybrid D1, B11) across four GLORYS12V1 horizons (2020 Test, 2019 retrospective Eval A, 2021 Eval A, 2021 Full Year) and "
        "independent in-situ ARGO profiles (49,033 deduplicated matchups across 3,825 profiles and 90 floats in 2021; 37,700 in 2019). "
        "Although Hybrid D1 achieves the lowest 2020 test unweighted RMSE (0.7927 °C vs. 0.9796 °C exact unrounded for persisted B8; "
        "historical unpersisted B8 benchmark 0.9800 °C), all reference-anchored models degrade severely out of year (1.1278–1.3070 °C), "
        "whereas B8 generalizes consistently across 2019 (0.8484 °C), 2021 Eval A (0.8151 °C), and 2021 Full Year (0.8873 °C). Against "
        "independent 2021 ARGO observations, B8 attains 1.0751 °C pooled RMSE (vs. 0.7520 °C for assimilated GLORYS12V1 and 1.4626–1.5421 °C "
        "for exploratory models), confirmed across five separate temporal-block and profile/float-clustered bootstrap schemes (two-sided "
        "finite-sample p = 0.001998)."
    )
    add_body(
        doc,
        "Subsurface ocean temperature, satellite remote sensing, deep learning, GRU, ocean reanalysis, ARGO floats, North Indian Ocean, vertical temperature reconstruction.",
        bold_prefix="Index Terms— ",
        italic=True,
    )

    # Section I & II
    add_heading_styled(doc, "I. Introduction", level=1)
    add_body(
        doc,
        "Subsurface ocean temperature governs upper-ocean heat content, mixed-layer energetics, baroclinic pressure gradients, tropical "
        "cyclone intensification, and monsoon-to-interannual climate coupling [Schott & McCreary 2001; Saji et al. 1999]. While satellite "
        "sensors provide daily synoptic surface coverage, direct interior measurements rely on sparse in-situ platforms such as the global "
        "Argo array [Roemmich et al. 2019; Wong et al. 2020]. Reconstructing a full 0–1,000 m profile in the North Indian Ocean is "
        "challenging due to monsoon wind reversals, steep thermocline gradients (50–200 m), Arabian Sea upwelling/mesoscale fronts, "
        "Bay of Bengal freshwater barrier layers [Thadathil et al. 2007], and interannual IOD/ENSO reorganizations. This study presents "
        "and forensically audits a leakage-controlled Conv2D–GRU satellite embedding framework (Baseline B8), demonstrates the in-year "
        "versus out-of-year generalization reversal of single-year-reference residual models, validates all frozen models against 49,033 "
        "deduplicated 2021 ARGO matchups with a live unfiltered ERDDAP QC audit, and enforces strict autocorrelation-aware inference and "
        "epistemic discipline."
    )

    add_heading_styled(doc, "II. Related Work", level=1)
    add_body(
        doc,
        "Prior satellite-to-subsurface reconstruction progressed from empirical normal modes and feed-forward neural networks in the "
        "Arabian Sea [Ali et al. 2004] to support vector machines [Su et al. 2015, 2018], clustering-neural networks [Lu et al. 2019], "
        "spatial CNNs [Han et al. 2019], temporal LSTMs [Su et al. 2021], and physics-guided GANs [Meng et al. 2023]. Modern pipelines "
        "fuse Level-4 OSTIA SST [Donlon et al. 2012; Good et al. 2020], DUACS altimetry [Taburet et al. 2019], Copernicus multi-observation "
        "SSS [Droghei et al. 2018], OSCAR currents [Bonjean & Lagerloef 2002], and CCMP winds [Atlas et al. 2011; Mears et al. 2019] "
        "using GLORYS12V1 reanalysis supervision [Lellouche et al. 2021] and independent Argo GDAC validation [Wong et al. 2020]."
    )

    # Section III
    add_heading_styled(doc, "III. Study Region and Data", level=1)
    add_body(
        doc,
        "The study domain covers the North Indian Ocean (5–30°N, 45–105°E) on a canonical 0.25° × 0.25° grid (101 × 241 = 24,341 cells; "
        "12,038 geographic ocean cells; 11,350 daily columns satisfying the joint four-way surface-and-target validity mask), divided at "
        "77.5°E into Arabian Sea and Bay of Bengal sub-basins across 15 canonical depths [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, "
        "300, 500, 700, 1000] m. Higher-resolution fields (OSTIA 0.05°, SSS 0.125°, GLORYS12V1 0.083°) undergo normalized bilinear "
        "regridding (>=50% valid ocean footprint); OSTIA SST is converted from K to °C; 6-hourly CCMP winds are averaged strictly within "
        "each UTC day; GLORYS12V1 is linearly interpolated vertically without downward seabed extrapolation (NaNs preserved)."
    )
    add_figure(doc, "fig01_study_region.png", "Fig. 1. North Indian Ocean canonical study domain (0.25°, 101 × 241) and deepest valid canonical depth (0–1,000 m).")

    # Section IV & V
    add_heading_styled(doc, "IV. Methodology & V. Experimental Design", level=1)
    add_body(
        doc,
        "For each valid ocean column, a causal spatiotemporal input cube X in R^{5×7×3×3} is extracted with partition-clamped causal "
        "indices t_tau = max(t - (5 - tau), t_part) and standardized using training-only statistics (2020 Days 0–252). The canonical B8 "
        "SpatiotemporalEmbeddingNet contains exactly 203,791 trainable parameters: time-distributed two-layer Conv2D encoder (20,736 "
        "params) -> two-layer GRU with hidden_size=128 (173,568 params) -> LayerNorm(128) (256 params) -> two-layer depth decoder "
        "(9,231 params), trained on 200,000 subsampled training columns for 4 epochs (Adam lr=1e-3, batch=1,024, masked MSE). Leap year "
        "2020 is partitioned into 253 train days (Jan 1–Sep 9), 6-day Purge 1, 48 validation days (Sep 16–Nov 2), 6-day Purge 2, and "
        "53 test days (Nov 9–Dec 31; 601,550 columns; 8,017,734 valid targets). Out-of-year evaluations comprise 2019 Eval A "
        "(retrospective, 252 d), 2021 Eval A (seasonal transfer, 252 d), and 2021 Full Year (annual transfer, 365 d). The persisted "
        "checkpoint b8_checkpoint.pt (SHA-256 c8c6a073...088e30; 2020 exact unrounded RMSE 0.979638 °C -> 0.9796 °C) generated all "
        "evaluations in this manuscript; the historical unpersisted certified benchmark (0.9800 °C in results/B8.json) is preserved separately."
    )
    add_figure(doc, "fig02_pipeline.png", "Fig. 2. End-to-end satellite embedding, depth-wise reconstruction, and dual evaluation pipeline.")
    add_figure(doc, "fig03_b8_architecture.png", "Fig. 3. Exact B8 Conv2D–GRU architecture and verified trainable parameter counts (203,791 parameters).")

    # Section VI & VII
    add_heading_styled(doc, "VI. Comparative Models & VII. Results and Discussion", level=1)
    add_body(
        doc,
        "Frozen B8 is compared against three exploratory models anchored to the 2020 Days 0–252 training-period reference field "
        "(b9_train_climatology.npz): B10 (Exp_C residual Conv2D–GRU + deep monotonicity lambda_mono=0.01 for z>=100 m; 203,791 params), "
        "Hybrid D1 (locked post-hoc linear blend of B8 and B10), and B11 (Exp_C1 unified dual-branch direct 0–30 m + residual 50–1000 m "
        "with lambda_mono=0.01 and lambda_trans=0.02; 203,791 params)."
    )

    t4_rows = []
    for h_key, h_lbl in [("2020_test", "2020 Test (53 d)"), ("2019_evalA", "2019 Eval A (252 d)"),
                         ("2021_evalA", "2021 Eval A (252 d)"), ("2021_full_year", "2021 Full Yr (365 d)")]:
        for m in ["B8", "B10", "Hybrid_D1", "B11"]:
            md = d_depth["horizons"][h_key]["models"][m]
            unw = "0.9796*" if (h_key == "2020_test" and m == "B8") else f"{md['recomputed_arithmetic_mean_depth_rmse']:.4f}"
            t4_rows.append([
                h_lbl, m.replace("_", " "), unw, f"{md['pooled_rmse']:.4f}",
                f"{md['overall_unweighted_mae']:.4f}", f"{md['overall_unweighted_bias']:+.4f}",
                f"{md['aggregates']['surface_0_30m']['rmse']:.4f}",
                f"{md['aggregates']['thermocline_50_200m']['rmse']:.4f}",
                f"{md['aggregates']['deep_300_1000m']['rmse']:.4f}",
            ])
    add_table(
        doc,
        "Table I. Reconciled Four-Model Performance Matrix Across All Four GLORYS12V1 Horizons (°C; *persisted B8 exact 0.979638 °C, historical 0.9800 °C)",
        ["Horizon", "Model", "Unw. RMSE", "Pooled", "MAE", "Bias", "Surf.", "Thermo.", "Deep"],
        t4_rows,
    )
    add_figure(doc, "fig07_cross_year_comparison.png", "Fig. 4. Four-model cross-year comparison (unweighted depth mean and pooled 3D RMSE vs. GLORYS12V1).")
    add_figure(doc, "fig06_rmse_vs_depth.png", "Fig. 5. Reconciled depth-wise RMSE across all 15 canonical depths (0–1,000 m) for all four horizons.")
    add_figure(doc, "fig08_layer_error_comparison.png", "Fig. 6. Surface, thermocline, and deep-ocean error comparison showing deep-layer collapse of 2020-reference models.")

    # Section VIII: Independent ARGO Validation
    add_heading_styled(doc, "VIII. Independent ARGO Observational Validation", level=1)
    f5 = d_qc["five_stage_pipeline_funnel_2021_full_year"]
    add_body(
        doc,
        f"Live 12-month unfiltered IFREMER ERDDAP auditing retrieved {f5['stage_1_unfiltered_source_observations_live_erddap']:,} "
        f"source observations in 2021 (0 missing/NaN). Exactly {f5['stage_2_qc_prefiltered_downloaded_observations_on_disk']:,} "
        "(97.4332%) pass temp_qc in {1, 2}, reconciling bit-for-bit (delta = 0) with the frozen QC-prefiltered on-disk CSV. "
        "Zero bad-pressure records passed temp_qc filtering, while 11,436 retained rows (0.81%) carried interpolated position_qc = 8 "
        "(strict all-four QC retention: 1,403,665 rows, 96.6459%). Spatial mapping (1,408,201), canonical depth matching (395,346), "
        "and minimum-|dz| deduplication yield 49,033 unique matchups across 90 physical floats and 3,825 vertical profiles "
        "(36,239 Arabian Sea; 11,872 Bay of Bengal)."
    )
    add_figure(doc, "fig11_argo_qc_funnel.png", "Fig. 7. 2021 Full-Year ARGO 5-stage pipeline funnel and live unfiltered ERDDAP QC audit.")
    add_figure(doc, "fig04_argo_spatial_distribution.png", "Fig. 8. Spatial and depth distribution of 2021 ARGO matchups (49,033 rows, 3,825 profiles, 90 floats).")
    add_figure(doc, "fig05_vertical_profiles.png", "Fig. 9. Vertical temperature profiles (0–1,000 m): Arabian Sea mean, Bay of Bengal mean, and a representative 14-level profile.")

    vm21 = d_argo["verified_metrics"]["2021_full_year"]
    g21_at = d_b8gl["all_repository_collocated_datasets"]["2021_full_year_complete"]["models_vs_glorys"]
    t8_rows = []
    for key, col in [("GLORYS", "glorys_temp"), ("B8", "b8_temp"), ("Hybrid_D1", "hybrid_d1_temp"),
                     ("B11", "b11_temp"), ("B10", "b10_temp")]:
        src = vm21["glorys_vs_argo"] if key == "GLORYS" else vm21["models_vs_argo"][key]
        pr = float(df_argo_2021.groupby("profile_id").apply(
            lambda g: np.sqrt(np.mean((g[col] - g["observed_temperature"]) ** 2)), include_groups=False).mean())
        fl = float(df_argo_2021.groupby("argo_id").apply(
            lambda g: np.sqrt(np.mean((g[col] - g["observed_temperature"]) ** 2)), include_groups=False).mean())
        t8_rows.append([
            f"{key.replace('_',' ')} vs. ARGO", f"{src['overall']['rmse']:.4f}", f"{src['overall']['mae']:.4f}",
            f"{src['overall']['bias']:+.4f}", f"{src['overall']['pearson_r']:.4f}", f"{pr:.4f}", f"{fl:.4f}",
        ])
    for m in ["B8", "Hybrid_D1", "B11", "B10"]:
        mc = g21_at[m]
        t8_rows.append([
            f"{m.replace('_',' ')} vs. GLORYS@ARGO", f"{mc['pooled_rmse_4dec']:.4f}", f"{mc['pooled_mae']:.4f}",
            f"{mc['pooled_bias']:+.4f}", f"{mc['pearson_r']:.4f}", f"{mc['profile_mean_rmse']:.4f}", f"{mc['float_mean_rmse']:.4f}",
        ])
    add_table(
        doc,
        "Table II. Three Strictly Separated 2021 Full-Year Observational Benchmarks (N = 49,033, 3,825 Profiles, 90 Floats; °C)",
        ["Comparison", "Point RMSE", "MAE", "Bias", "Pearson R", "Profile Mean", "Float Mean"],
        t8_rows,
    )
    add_figure(doc, "fig09_argo_performance_comparison.png", "Fig. 10. Direct agreement vs. in-situ ARGO and ML vs. GLORYS12V1 at ARGO coordinates (strictly separated).")

    # Section IX
    add_heading_styled(doc, "IX. Statistical Analysis (Five Strictly Separate Bootstrap Schemes)", level=1)
    add_body(
        doc,
        "Five separate paired bootstrap schemes (B = 1,000, seed = 42)—ARGO profile-clustered, ARGO float-clustered, and GLORYS 3-day, "
        "7-day, and 14-day temporal blocks—confirm every comparative ranking with b = 0/1,000 exceedances (finite-sample p_one = 0.000999, "
        "p_two = 0.001998; centered-null b_null = 0/1,000, p_null = 0.000999). Float clustering widens ARGO 95% CIs by 3.5–5.1x relative "
        "to profile clustering (e.g., 2021 Full Year Hybrid D1 - B8: [+0.2834, +0.4817] °C float vs. [+0.3688, +0.4074] °C profile), "
        "while strictly excluding zero."
    )
    add_figure(doc, "fig10_bootstrap_ci.png", "Fig. 11. Paired bootstrap 95% confidence intervals across all five resampling schemes (B = 1,000, seed = 42).")

    # Sections X, XI, XII
    add_heading_styled(doc, "X. Physical Interpretation, XI. Limitations, & XII. Conclusion", level=1)
    add_body(
        doc,
        "Physical interpretations strictly separate direct empirical findings (Hybrid D1 2020 advantage; B8 out-of-year and ARGO "
        "superiority; GLORYS vs. ARGO 0.7520 °C discrepancy), supported interpretations (2020 single-year reference drift under 2019 "
        "positive IOD and 2021 La Nina regimes; Arabian Sea vs. Bay of Bengal hydrographic contrast), untested hypotheses requiring "
        "ablation (Rossby/Kelvin baroclinic wave coupling), and unsupported claims (calling GLORYS an absolute ground-truth ceiling or "
        "calling b9_train_climatology.npz a multi-year climatology)."
    )
    add_body(
        doc,
        "Scoped Model-Selection Conclusion: B8 is the canonical model for the current evaluated research system. Other models are not "
        "selected for the current production baseline because of their weaker generalization and ARGO performance.",
        bold_prefix="Conclusion: ",
    )

    doc.save(OUT_DOCX)
    print(f"[SUCCESS] Generated editable manuscript: {OUT_DOCX}")


if __name__ == "__main__":
    main()
