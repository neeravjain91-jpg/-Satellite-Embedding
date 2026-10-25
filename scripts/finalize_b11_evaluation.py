"""
scripts/finalize_b11_evaluation.py
Completes Phase 5, Phase 6, and Phase 7 artifact generation for B11
using already trained and verified model checkpoints and predictions.
"""

import os
import sys
import time
import json
import hashlib
import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS, CANONICAL_FEATURES, CANONICAL_LATS, CANONICAL_LONS
from preprocessing.tabular_dataset import load_tabular_dataset
from models.baselines import B1_Climatology
from models.metrics_engine import compute_comprehensive_metrics
from scripts.evaluate_confusion_matrix import REGIME_BINS, REGIME_LABELS, evaluate_regimes
from scripts.train_b3_to_b8 import compute_paired_block_bootstrap
from scripts.train_b11_unified import compute_inversion_rate, compute_interface_continuity, sha256_file


def main():
    print("=" * 85)
    print("FINALIZING B11 EVALUATION AND ARTIFACT GENERATION")
    print("=" * 85)
    
    out_dir = os.path.join(repo_root, "results", "exploratory")
    seed = 42
    
    # 1. Ingest Dataset
    print("\n[1] Ingesting canonical dataset (tabular arrays)...")
    dataset = load_tabular_dataset(build_context=False)
    train_data = dataset["train"]
    val_data = dataset["val"]
    test_data = dataset["test"]
    
    # 2. Climatology Reference
    print("\n[2] Ingesting training-only climatology reference...")
    clim_npz_path = os.path.join(out_dir, "b9_train_climatology.npz")
    b1_model = B1_Climatology()
    b1_model.fit(train_data)
    y_clim_val = b1_model.predict(val_data)
    y_clim_test = b1_model.predict(test_data)
    clim_sha256 = sha256_file(clim_npz_path) if os.path.exists(clim_npz_path) else "N/A"
    
    # 3. Load Experiments Registry
    reg_path = os.path.join(out_dir, "b11_experiments_registry.json")
    with open(reg_path, "r", encoding="utf-8") as f:
        exp_results = json.load(f)
        
    winner = "Exp_C1"
    winner_info = exp_results[winner]
    print(f"\n[3] Winning Candidate: {winner} ({winner_info['name']})")
    
    # 4. Checksums
    b11_ckpt_path = os.path.join(out_dir, "b11_checkpoint.pt")
    b11_ckpt_sha = sha256_file(b11_ckpt_path)
    b11_val_path = os.path.join(out_dir, "b11_val_predictions.npy")
    b11_val_sha = sha256_file(b11_val_path)
    b11_test_path = os.path.join(out_dir, "b11_test_predictions.npy")
    b11_test_sha = sha256_file(b11_test_path)
    
    test_preds = np.load(b11_test_path)
    print(f"Loaded test predictions: shape {test_preds.shape} (SHA-256: {b11_test_sha[:16]}...)")
    
    # 5. Compute Comprehensive Test Metrics
    print("\n[4] Computing comprehensive test metrics on 8,017,734 valid targets...")
    test_met, _ = compute_comprehensive_metrics(
        y_true=test_data["Y"], y_pred=test_preds, mask=test_data["mask"], y_clim=y_clim_test,
        lats=test_data["lat"], lons=test_data["lon"], time_indices=test_data["time_idx"]
    )
    test_unw_rmse = float(test_met["unweighted_depth_mean"]["rmse"])
    test_unw_mae = float(test_met["unweighted_depth_mean"]["mae"])
    test_unw_bias = float(test_met["unweighted_depth_mean"]["bias"])
    test_unw_r2 = float(test_met["unweighted_depth_mean"]["r2"])
    
    test_depth_dict = {float(entry["depth_m"]): float(entry["rmse"]) for entry in test_met["depth_breakdown"]}
    test_surf_rmse = float(np.mean([test_depth_dict[d] for d in [0.0, 5.0, 10.0, 20.0, 30.0]]))
    test_thermo_rmse = float(np.mean([test_depth_dict[d] for d in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]]))
    test_deep_rmse = float(np.mean([test_depth_dict[d] for d in [300.0, 500.0, 700.0, 1000.0]]))
    
    test_arabian_rmse = float(test_met.get("regions", {}).get("arabian_sea", {}).get("weighted_rmse", 0.0))
    test_bob_rmse = float(test_met.get("regions", {}).get("bay_of_bengal", {}).get("weighted_rmse", 0.0))
    
    test_upper_inv_pct = compute_inversion_rate(test_preds, test_data["mask"], d_start=0, d_end=5)
    test_deep_inv_pct = compute_inversion_rate(test_preds, test_data["mask"], d_start=7, d_end=14)
    test_continuity = compute_interface_continuity(test_preds, y_clim_test, test_data["mask"], d_shallow=4, d_deep=5)
    
    # 6. Thermal Regime Evaluation
    print("\n[5] Computing 6-regime thermal confusion matrix...")
    flat_true = test_data["Y"][test_data["mask"]].flatten()
    flat_pred = test_preds[test_data["mask"]].flatten()
    reg_eval = evaluate_regimes(flat_true, flat_pred, bins=REGIME_BINS, labels=REGIME_LABELS)
    severe_outliers = int(round(reg_eval["beyond_1_bin_pct"] / 100.0 * reg_eval["total_evaluated_samples"]))
    
    # 7. Paired Block-Bootstrap vs Hybrid D1 and Certified B8
    print("\n[6] Computing paired block-bootstrap on test set (N=500 resamples)...")
    hybrid_test_preds = np.load(os.path.join(out_dir, "hybrid_candidate_d1_test_predictions.npy"))
    b8_test_preds = np.load(os.path.join(out_dir, "b8_test_predictions.npy"))
    
    boot_test_hyb, _ = compute_paired_block_bootstrap(
        y_true=test_data["Y"],
        y_pred_m=test_preds,
        y_pred_b1=hybrid_test_preds,
        mask=test_data["mask"],
        time_indices=test_data["time_idx"],
        block_length_days=7,
        n_bootstraps=500,
        random_seed=seed
    )
    boot_test_b8, _ = compute_paired_block_bootstrap(
        y_true=test_data["Y"],
        y_pred_m=test_preds,
        y_pred_b1=b8_test_preds,
        mask=test_data["mask"],
        time_indices=test_data["time_idx"],
        block_length_days=7,
        n_bootstraps=500,
        random_seed=seed
    )
    ci_res_test_low = float(boot_test_hyb["unweighted_delta_rmse"]["ci_95_low"])
    ci_res_test_high = float(boot_test_hyb["unweighted_delta_rmse"]["ci_95_high"])
    ci_res_b8_low = float(boot_test_b8["unweighted_delta_rmse"]["ci_95_low"])
    ci_res_b8_high = float(boot_test_b8["unweighted_delta_rmse"]["ci_95_high"])
    
    print("\n" + "=" * 85)
    print("FINAL HELD-OUT TEST PERFORMANCE SUMMARY")
    print("=" * 85)
    print(f"Overall Column-Averaged Test RMSE: {test_unw_rmse:.4f}°C")
    print(f"Overall Test MAE:                 {test_unw_mae:.4f}°C")
    print(f"Overall Test Bias:                {test_unw_bias:+.4f}°C")
    print(f"Overall Test R²:                  {test_unw_r2:.4f}")
    print(f"Surface RMSE (0-30m):             {test_surf_rmse:.4f}°C")
    print(f"Thermocline RMSE (50-200m):       {test_thermo_rmse:.4f}°C")
    print(f"Deep-Ocean RMSE (300-1000m):      {test_deep_rmse:.4f}°C")
    print(f"Arabian Sea Regional RMSE:        {test_arabian_rmse:.4f}°C")
    print(f"Bay of Bengal Regional RMSE:      {test_bob_rmse:.4f}°C")
    print(f"Exact Thermal Accuracy:           {reg_eval['accuracy_pct']:.2f}%")
    print(f"Within +/- 1 Regime:              {reg_eval['within_1_bin_pct']:.2f}%")
    print(f"Severe Outliers (> 1 Regime):     {severe_outliers:,}")
    print(f"Cohen's Kappa:                    {reg_eval['cohen_kappa']:.4f}")
    print(f"Deep Inversion Rate (100-1000m):  {test_deep_inv_pct:.2f}%")
    print(f"Interface Step RMSE (30-50m):     {test_continuity['step_rmse']:.4f}°C")
    print(f"Paired 95% CI vs Hybrid D1:       [{ci_res_test_low:+.4f}, {ci_res_test_high:+.4f}]°C")
    print(f"Paired 95% CI vs Certified B8:    [{ci_res_b8_low:+.4f}, {ci_res_b8_high:+.4f}]°C")
    
    # Save Final B11 Results JSON
    b11_master_results = {
        "model_id": "B11",
        "model_name": "Unified Dual-Branch Spatiotemporal Embedding Model",
        "status": "EXPLORATORY \u2022 NON-CANONICAL RESEARCH ARTIFACT",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "winning_configuration": winner_info,
        "experiments_registry": exp_results,
        "reproducibility": {
            "seed": seed,
            "backbone": "Conv2D (patch 3x3) + GRU (window T=5, hidden 128) + LayerNorm(128)",
            "decoder": "Shared Linear(128->64) + Branch A Linear(64->5) + Branch B Linear(64->10)",
            "parameters": winner_info["parameters"],
            "training_samples": 200000,
            "training_epochs": 4,
            "batch_size": 1024,
            "learning_rate": 1e-3,
            "optimizer": "Adam",
            "pytorch_version": torch.__version__,
            "numpy_version": np.__version__
        },
        "validation_metrics": winner_info["metrics"],
        "test_metrics": {
            "overall_unweighted_rmse": round(test_unw_rmse, 4),
            "overall_unweighted_mae": round(test_unw_mae, 4),
            "overall_unweighted_bias": round(test_unw_bias, 4),
            "overall_unweighted_r2": round(test_unw_r2, 4),
            "surface_mean_rmse_0_30m": round(test_surf_rmse, 4),
            "thermocline_mean_rmse_50_200m": round(test_thermo_rmse, 4),
            "deep_mean_rmse_300_1000m": round(test_deep_rmse, 4),
            "arabian_sea_rmse": round(test_arabian_rmse, 4),
            "bay_of_bengal_rmse": round(test_bob_rmse, 4),
            "upper_ocean_inversion_pct_0_50m": round(test_upper_inv_pct, 4),
            "deep_ocean_inversion_pct_100_1000m": round(test_deep_inv_pct, 4),
            "interface_continuity": test_continuity,
            "thermal_accuracy_pct": round(reg_eval["accuracy_pct"], 2),
            "within_1_bin_pct": round(reg_eval["within_1_bin_pct"], 2),
            "severe_outliers_count": severe_outliers,
            "cohen_kappa": round(reg_eval["cohen_kappa"], 4),
            "paired_bootstrap_vs_hybrid_ci95": [ci_res_test_low, ci_res_test_high],
            "paired_bootstrap_vs_b8_ci95": [ci_res_b8_low, ci_res_b8_high]
        },
        "test_depth_rmse": test_depth_dict,
        "artifact_checksums": {
            "b11_checkpoint_pt": b11_ckpt_sha,
            "b11_val_predictions_npy": b11_val_sha,
            "b11_test_predictions_npy": b11_test_sha,
            "b9_train_climatology_npz": clim_sha256
        }
    }
    
    b11_json_path = os.path.join(out_dir, "B11_unified_results.json")
    with open(b11_json_path, "w", encoding="utf-8") as f:
        json.dump(b11_master_results, f, indent=2)
    print(f"\nSaved master B11 results JSON to {b11_json_path}.")
    
    # Save Confusion Matrix JSON
    conf_json_path = os.path.join(out_dir, "b11_thermal_confusion_matrix.json")
    conf_save = {
        "model_id": "B11",
        "description": "6-Regime Thermal Confusion Matrix on 8,017,734 Valid Test Targets",
        "regime_labels": REGIME_LABELS,
        "regime_bins": REGIME_BINS,
        "confusion_matrix": reg_eval["confusion_matrix"],
        "accuracy_pct": reg_eval["accuracy_pct"],
        "within_1_bin_pct": reg_eval["within_1_bin_pct"],
        "severe_outliers_count": severe_outliers,
        "cohen_kappa": reg_eval["cohen_kappa"]
    }
    with open(conf_json_path, "w", encoding="utf-8") as f:
        json.dump(conf_save, f, indent=2)
    print(f"Saved confusion matrix JSON to {conf_json_path}.")
    print("\nALL B11 EVALUATIONS AND ARTIFACT PERSISTENCE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
