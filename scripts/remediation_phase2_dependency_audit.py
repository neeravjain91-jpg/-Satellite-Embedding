"""
scripts/remediation_phase2_dependency_audit.py

Phase 2 Remediation: Training & Evaluation Dependency Analysis.
Audits every historical model (B1, B8, B9, B10, Hybrid D1, B11) across:
  - Training targets
  - Residual definitions
  - Input features
  - Loss calculations (residual MSE, deep monotonicity L_mono, interface L_trans)
  - 2020 Test inference
  - Out-of-year (2019, 2021) & ARGO inference
  - Evaluation baselines

Generates:
  - results/remediation/model_dependency_matrix.json
"""

import os
import sys
import json
import hashlib
import datetime
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def sha256_file(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def main():
    clim_audit = json.load(open(os.path.join(ROOT, "results/remediation/climatology_integrity_audit.json"), encoding="utf-8"))

    # Dependency graph (directed edges: artifact -> downstream consumer -> stage -> affected?)
    dependency_graph = {
        "nodes": [
            {"id": "zarr_2020_train", "type": "data", "path": "data/processed/ml_dataset_full-year_target.zarr (Days 0..252)", "status": "CLEAN"},
            {"id": "b1_legacy_fit_predict", "type": "code", "path": "models/baselines.py:B1_Climatology (L221, L238-239)", "status": "DEFECTIVE_KEYS_SELF_CONSISTENT_IN_MEMORY"},
            {"id": "b9_train_climatology_npz", "type": "artifact", "path": "results/exploratory/b9_train_climatology.npz", "sha256": sha256_file("results/exploratory/b9_train_climatology.npz"), "status": "CORRUPTED_75_69_PCT_ACTIVE_OCEAN_CELLS"},
            {"id": "b8_historical_json", "type": "benchmark", "path": "results/B8.json", "sha256": sha256_file("results/B8.json"), "status": "NOT_INDEPENDENTLY_REPRODUCIBLE_UNPERSISTED"},
            {"id": "b8_persisted_ckpt", "type": "checkpoint", "path": "results/exploratory/b8_checkpoint.pt", "sha256": sha256_file("results/exploratory/b8_checkpoint.pt"), "status": "UNAFFECTED"},
            {"id": "b9_ckpt", "type": "checkpoint", "path": "results/exploratory/b9_checkpoint.pt", "sha256": sha256_file("results/exploratory/b9_checkpoint.pt"), "status": "TRAINING_CLEAN_OOY_NOT_EVALUATED"},
            {"id": "b10_ckpt", "type": "checkpoint", "path": "results/exploratory/b10_checkpoint.pt", "sha256": sha256_file("results/exploratory/b10_checkpoint.pt"), "status": "TRAINING_CLEAN_OOY_CORRUPTED"},
            {"id": "hybrid_d1_cfg", "type": "config", "path": "results/exploratory/hybrid_d1_locked_config.json", "sha256": sha256_file("results/exploratory/hybrid_d1_locked_config.json"), "status": "2020_CLEAN_OOY_CORRUPTED_VIA_B10"},
            {"id": "b11_ckpt", "type": "checkpoint", "path": "results/exploratory/b11_checkpoint.pt", "sha256": sha256_file("results/exploratory/b11_checkpoint.pt"), "status": "TRAINING_CLEAN_OOY_CORRUPTED"},
            {"id": "eval_2019_2021_argo", "type": "evaluation", "path": "scripts/evaluate_2019_generalization.py; scripts/evaluate_2021_generalization.py; scripts/execute_complete_argo_validation.py", "status": "INVALID_FOR_B1_B10_HYBRID_D1_B11"},
        ],
        "edges": [
            {"from": "zarr_2020_train", "to": "b1_legacy_fit_predict", "relation": "fits B1_Climatology on Days 0..252"},
            {"from": "b1_legacy_fit_predict", "to": "b9_train_climatology_npz", "relation": "CRITICAL_BREAK: train_b9_residual.py L98-104 queries true (lat,lon) against corrupted (floor(lat), lon+250/500/750) keys -> 8,591/11,350 active cells (75.69%) silently fall back to global_depth_clim"},
            {"from": "b1_legacy_fit_predict", "to": "b9_ckpt", "relation": "2020 training & test residual targets via B1.predict() (max|diff| = 0.000e+00 C vs corrected)"},
            {"from": "b1_legacy_fit_predict", "to": "b10_ckpt", "relation": "2020 training, L_mono, val, & test via B1.predict() (max|diff| = 0.000e+00 C vs corrected)"},
            {"from": "b1_legacy_fit_predict", "to": "b11_ckpt", "relation": "2020 training (50-1000m), L_mono, L_trans, val, & test via B1.predict() (max|diff| = 0.000e+00 C vs corrected)"},
            {"from": "b8_persisted_ckpt", "to": "hybrid_d1_cfg", "relation": "surface/transition blend component (1-alpha_d)*B8 (unaffected)"},
            {"from": "b10_ckpt", "to": "hybrid_d1_cfg", "relation": "subsurface blend component alpha_d*B10 (2020 clean; OOY corrupted via b9_train_climatology_npz)"},
            {"from": "b9_train_climatology_npz", "to": "eval_2019_2021_argo", "relation": "CORRUPTS out-of-year 2019, 2021 Eval A, 2021 Full Year, and 2019/2021 ARGO predictions for B1, B10, Hybrid D1, and B11"},
        ],
    }

    models_matrix = {
        "B8_historical_benchmark_json": {
            "artifact": "results/B8.json",
            "sha256": sha256_file("results/B8.json"),
            "climatology_dependency": {
                "training_targets": "None (direct absolute thetao)",
                "residual_definitions": "None",
                "input_features": "None (7 standardized satellite channels only)",
                "loss_calculation": "None (masked MSE on absolute thetao)",
                "inference_2020_test": "None",
                "inference_ooy_and_argo": "Not evaluated (weights never persisted to disk)",
                "evaluation_baselines": "Compared against B1 (clean in 2020)"
            },
            "validity_classification": "Not independently reproducible",
            "justification": "Unaffected by climatology bug, but generated in memory without torch.manual_seed or checkpoint persistence (0.9800 C benchmark preserved untouched as historical reference)."
        },
        "B8_persisted_canonical": {
            "artifact": "results/exploratory/b8_checkpoint.pt",
            "sha256": sha256_file("results/exploratory/b8_checkpoint.pt"),
            "climatology_dependency": {
                "training_targets": "None",
                "residual_definitions": "None",
                "input_features": "None",
                "loss_calculation": "None",
                "inference_2020_test": "None (forward-pass verified <= 1.14e-5 C)",
                "inference_ooy_and_argo": "None (forward-pass verified <= 7.63e-6 C across 2019/2021)",
                "evaluation_baselines": "Historical cross-model ranking vs B10/Hybrid D1/B11 was INVALID due to competitor corruption"
            },
            "validity_classification": "Unaffected",
            "justification": "B8's own predictions across 2020, 2019, 2021, and ARGO have zero climatology dependency and remain completely valid (though historical ARGO metrics still require TEOS-10 physical correction in Phase 4, and all comparative claims against B10/Hybrid D1/B11 were invalid)."
        },
        "B1_Climatology_baseline": {
            "artifact": "models/baselines.py:B1_Climatology + results/exploratory/b9_train_climatology.npz",
            "sha256": sha256_file("results/exploratory/b9_train_climatology.npz"),
            "climatology_dependency": {
                "training_targets": "N/A (defines climatology)",
                "residual_definitions": "Defines T_clim(h,w,z)",
                "input_features": "None",
                "loss_calculation": "None",
                "inference_2020_test": "Unaffected in-memory via B1.predict() (max|diff| = 0.0 C)",
                "inference_ooy_and_argo": "CORRUPTED in 2019/2021 JSONs (loaded corrupted b9_train_climatology.npz where 75.69% of active ocean cells were replaced by global_depth_clim)",
                "evaluation_baselines": "Historical 2019/2021 B1 baseline RMSEs are INVALID"
            },
            "validity_classification": "Invalid for corrected model claims",
            "justification": "2020 B1 baseline (1.2582 C) is unaffected; 2019 and 2021 B1 baselines loaded the corrupted .npz and are invalid."
        },
        "B9_residual": {
            "artifact": "results/exploratory/b9_checkpoint.pt",
            "sha256": sha256_file("results/exploratory/b9_checkpoint.pt"),
            "climatology_dependency": {
                "training_targets": "Used in-memory B1_Climatology.predict(train_data) -> max|diff| = 0.000e+00 C vs corrected (CLEAN)",
                "residual_definitions": "Delta_theta = thetao - B1.predict() over 0..1000m (CLEAN in 2020)",
                "input_features": "None (7 standardized satellite channels only)",
                "loss_calculation": "Unweighted residual MSE on CLEAN 2020 residuals",
                "inference_2020_test": "Used in-memory B1.predict(test_data) -> CLEAN",
                "inference_ooy_and_argo": "Not included in 2019/2021/ARGO evaluation; however serialized b9_train_climatology.npz produced by train_b9_residual.py WAS corrupted",
                "evaluation_baselines": "Retrained in Phase 3 using corrected_training_climatology.npz for full provenance closure"
            },
            "validity_classification": "Affected but diagnostically recoverable",
            "justification": "2020 B9 weights were trained on bit-exact local residuals via self-consistent B1.predict(), but train_b9_residual.py produced the corrupted .npz artifact. B9 is fully retrained from scratch on corrected_training_climatology.npz in Phase 3."
        },
        "B10_depth_aware_residual": {
            "artifact": "results/exploratory/b10_checkpoint.pt",
            "sha256": sha256_file("results/exploratory/b10_checkpoint.pt"),
            "climatology_dependency": {
                "training_targets": "Used in-memory B1_Climatology.predict(train_data) -> max|diff| = 0.000e+00 C vs corrected (CLEAN)",
                "residual_definitions": "Delta_theta = thetao - B1.predict() over 0..1000m (CLEAN in 2020)",
                "input_features": "None (7 standardized satellite channels only)",
                "loss_calculation": "Unweighted residual MSE + deep monotonicity L_mono(B1.predict() + pred_res) -> CLEAN in 2020",
                "inference_2020_test": "Used in-memory B1.predict(test_data) -> CLEAN (0.8672 C)",
                "inference_ooy_and_argo": "CATASTROPHICALLY CORRUPTED: evaluate_2019/2021 added corrupted b9_train_climatology.npz (75.69% active ocean cells replaced with global_depth_clim), inflating 2019/2021/ARGO RMSE by +0.41 to +0.54 C",
                "evaluation_baselines": "All historical 2019, 2021, and ARGO B10 results are INVALID"
            },
            "validity_classification": "Invalid for corrected model claims",
            "justification": "Historical 2019/2021/ARGO B10 metrics (1.2840 / 1.2796 / 1.3070 / ARGO 1.5421 C) are completely invalid artifacts of the corrupted .npz. Even though 2020 weights were trained on clean in-memory B1.predict() (diagnostically recoverable), Phase 3 retrains B10 across 3 deterministic seeds directly on corrected_training_climatology.npz."
        },
        "Hybrid_D1_locked_blend": {
            "artifact": "results/exploratory/hybrid_d1_locked_config.json",
            "sha256": sha256_file("results/exploratory/hybrid_d1_locked_config.json"),
            "climatology_dependency": {
                "training_targets": "None (post-hoc blend of B8 and B10)",
                "residual_definitions": "Inherits B10 residual definition with weight alpha_d (0.2 at 20m, 0.5 at 30m, 0.8 at 50m, 1.0 at 75-1000m)",
                "input_features": "None",
                "loss_calculation": "None (selected on 2020 validation split using clean B8 + clean B10)",
                "inference_2020_test": "CLEAN (0.7927 C; blends clean B8 + clean 2020 B10)",
                "inference_ooy_and_argo": "CATASTROPHICALLY CORRUPTED: inherited corrupted B10 predictions at z >= 20m (100% weight at 75-1000m), inflating 2019/2021/ARGO RMSE by +0.33 to +0.48 C",
                "evaluation_baselines": "All historical 2019, 2021, and ARGO Hybrid D1 results are INVALID"
            },
            "validity_classification": "Invalid for corrected model claims",
            "justification": "Historical 2019/2021/ARGO Hybrid D1 metrics (1.1453 / 1.1362 / 1.1794 / ARGO 1.4626 C) are invalid due to corrupted B10 subsurface predictions. Rebuilt in Phase 3 strictly on 2020 Validation using frozen B8 + retrained corrected B10."
        },
        "B11_unified_dual_branch": {
            "artifact": "results/exploratory/b11_checkpoint.pt",
            "sha256": sha256_file("results/exploratory/b11_checkpoint.pt"),
            "climatology_dependency": {
                "training_targets": "0-30m: direct absolute thetao (None); 50-1000m: residual via in-memory B1.predict(train_data) -> max|diff| = 0.000e+00 C vs corrected (CLEAN)",
                "residual_definitions": "Subsurface branch (50-1000m, 10 depths) adds y_clim; Surface branch (0-30m, 5 depths) direct",
                "input_features": "None (7 standardized satellite channels only)",
                "loss_calculation": "Masked MSE + L_mono(z>=100m) + L_trans(30-50m vs y_clim) -> CLEAN in 2020",
                "inference_2020_test": "Used in-memory B1.predict(test_data) -> CLEAN (0.8015 C)",
                "inference_ooy_and_argo": "CATASTROPHICALLY CORRUPTED on 50-1000m (surface 0-30m unaffected): evaluate_2019/2021 passed corrupted b9_train_climatology.npz as y_clim, inflating 2019/2021/ARGO RMSE by +0.31 to +0.47 C",
                "evaluation_baselines": "All historical 2019, 2021, and ARGO B11 results are INVALID"
            },
            "validity_classification": "Invalid for corrected model claims",
            "justification": "Historical 2019/2021/ARGO B11 metrics (1.1363 / 1.1278 / 1.1806 / ARGO 1.4817 C) are invalid on depths 50-1000m due to corrupted .npz. Retrained across 3 deterministic seeds in Phase 3 directly on corrected_training_climatology.npz."
        },
    }

    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_climatology_audit": "results/remediation/climatology_integrity_audit.json",
        "key_empirical_proof": {
            "legacy_B1_predict_vs_corrected_2020_train_max_abs_diff_C": clim_audit["legacy_bug_reproduction"]["legacy_B1_predict_vs_corrected_on_2020_valid_cells_max_abs_diff_C"]["2020_train"],
            "legacy_B1_predict_vs_corrected_2020_val_max_abs_diff_C": clim_audit["legacy_bug_reproduction"]["legacy_B1_predict_vs_corrected_on_2020_valid_cells_max_abs_diff_C"]["2020_val"],
            "legacy_B1_predict_vs_corrected_2020_test_max_abs_diff_C": clim_audit["legacy_bug_reproduction"]["legacy_B1_predict_vs_corrected_on_2020_valid_cells_max_abs_diff_C"]["2020_test"],
            "conclusion": (
                "Historical 2020 training, validation, and test runs of B9, B10, Hybrid D1, and B11 did NOT train on corrupted residuals "
                "because B1_Climatology.predict() applied the same collision-free buggy hash in memory (0.0 C difference vs. corrected). "
                "Corruption occurred exclusively when train_b9_residual.py serialized b9_train_climatology.npz and out-of-year evaluation "
                "scripts reloaded it. Nevertheless, per Phase 3 discipline, all affected models (B9, B10, Hybrid D1, B11) are retrained "
                "from scratch across 3 deterministic seeds directly against corrected_training_climatology.npz using validation-only selection."
            ),
        },
        "dependency_graph": dependency_graph,
        "model_impact_matrix": models_matrix,
    }
    out_path = os.path.join(ROOT, "results/remediation/model_dependency_matrix.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
