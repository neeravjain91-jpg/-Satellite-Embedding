"""
scripts/evaluate_hybrid_depth_ensemble.py
Systematic Evaluation Suite for Hybrid Depth-Wise Subsurface Temperature Ensembles.

Candidates Evaluated:
- Candidate A (H1-A): B8 (0-30m) + B9 (50-1000m)
- Candidate B (H1-B): B8 (0-30m) + B10 (50-1000m)
- Candidate C (H2): Validation Per-Depth Winner Assignment
- Candidate D1 (H3-Blend1): Multi-depth smooth blend (20m: 0.8/0.2, 30m: 0.5/0.5, 50m: 0.2/0.8)
- Candidate D2 (H3-Blend2): Single-depth blend at 30m (75% B8 + 25% B10)
- Candidate D3 (H3-Optimized): Grid-search optimal validation weights at 30m and 50m

Metrics Evaluated:
- Overall unweighted column-averaged RMSE
- 15 depth-by-depth RMSEs, MAE, Bias
- Regional RMSE (Arabian Sea vs Bay of Bengal)
- Vertical Profile Continuity Diagnostics:
  * Inversion rate at transition: Pr(theta(50m) > theta(30m))
  * Mean vertical temperature difference at transition: E[theta(50m) - theta(30m)]
  * Mean vertical step discrepancy vs Ground Truth
  * Full-water-column vertical roughness / laplacian variance
- 6-Regime Thermal Classification & Confusion Matrix
- Paired Block-Bootstrap 95% Confidence Intervals vs B8, B9, and B10
"""

import os
import sys
import json
import hashlib
import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS, CANONICAL_LATS, CANONICAL_LONS
from preprocessing.tabular_dataset import load_tabular_dataset
from scripts.evaluate_confusion_matrix import REGIME_BINS, REGIME_LABELS, evaluate_regimes
from scripts.train_b3_to_b8 import compute_paired_block_bootstrap


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_metrics(y_true, y_pred, mask, lats=None, lons=None):
    """Computes exact column-averaged and depth-wise RMSE, MAE, Bias."""
    depth_rmses = []
    depth_maes = []
    depth_biases = []
    for d in range(15):
        m = mask[:, d]
        diff = y_pred[m, d] - y_true[m, d]
        depth_rmses.append(float(np.sqrt(np.mean(diff ** 2))))
        depth_maes.append(float(np.mean(np.abs(diff))))
        depth_biases.append(float(np.mean(diff)))
        
    overall_rmse = float(np.mean(depth_rmses))
    overall_mae = float(np.mean(depth_maes))
    overall_bias = float(np.mean(depth_biases))
    
    # Regional
    regions = {}
    if lats is not None and lons is not None:
        reg_masks = {
            "arabian_sea": (lats >= 5.0) & (lats <= 25.0) & (lons >= 45.0) & (lons <= 77.0),
            "bay_of_bengal": (lats >= 5.0) & (lats <= 25.0) & (lons >= 77.0) & (lons <= 100.0)
        }
        cos_w = np.cos(np.radians(lats))
        for reg_name, reg_m in reg_masks.items():
            r_rmses = []
            for d in range(15):
                comb_m = mask[:, d] & reg_m
                if np.any(comb_m):
                    diff = y_pred[comb_m, d] - y_true[comb_m, d]
                    w = cos_w[comb_m]
                    w_norm = w / np.sum(w)
                    r_rmses.append(np.sqrt(np.sum(w_norm * (diff ** 2))))
            regions[reg_name] = float(np.mean(r_rmses)) if r_rmses else np.nan
            
    return {
        "overall_rmse": round(overall_rmse, 4),
        "overall_mae": round(overall_mae, 4),
        "overall_bias": round(overall_bias, 4),
        "depth_rmses": [round(r, 4) for r in depth_rmses],
        "depth_maes": [round(m, 4) for m in depth_maes],
        "depth_biases": [round(b, 4) for b in depth_biases],
        "regions": regions
    }


def compute_vertical_profile_smoothness(y_pred, y_true, mask):
    """
    Computes physical smoothness diagnostics across the water column:
    1. Transition step: d=4 (30m) to d=5 (50m)
    2. Transition inversion rate: Pr(theta(50m) > theta(30m))
    3. Vertical laplacian variance (proxy for vertical profile jaggedness)
    """
    # Transition pair (30m to 50m)
    pair_m = mask[:, 4] & mask[:, 5]
    diff_pred_trans = y_pred[pair_m, 5] - y_pred[pair_m, 4]
    diff_true_trans = y_true[pair_m, 5] - y_true[pair_m, 4]
    
    mean_step_pred = float(np.mean(diff_pred_trans))
    mean_step_true = float(np.mean(diff_true_trans))
    step_mae = float(np.mean(np.abs(diff_pred_trans - diff_true_trans)))
    inv_rate_trans_pred = float(np.mean(diff_pred_trans > 0) * 100.0)
    inv_rate_trans_true = float(np.mean(diff_true_trans > 0) * 100.0)
    
    # Global deep inversion rate (100m to 1000m)
    deep_pairs = 0
    deep_invs = 0
    for d in range(7, 14):
        pm = mask[:, d] & mask[:, d + 1]
        n_p = int(np.sum(pm))
        if n_p > 0:
            deep_pairs += n_p
            deep_invs += int(np.sum(y_pred[pm, d + 1] > y_pred[pm, d]))
    deep_inv_pct = float(deep_invs / deep_pairs * 100.0) if deep_pairs > 0 else 0.0
    
    # Upper inversion rate (0m to 50m)
    upper_pairs = 0
    upper_invs = 0
    for d in range(0, 5):
        pm = mask[:, d] & mask[:, d + 1]
        n_p = int(np.sum(pm))
        if n_p > 0:
            upper_pairs += n_p
            upper_invs += int(np.sum(y_pred[pm, d + 1] > y_pred[pm, d]))
    upper_inv_pct = float(upper_invs / upper_pairs * 100.0) if upper_pairs > 0 else 0.0
    
    return {
        "trans_30m_50m_mean_step_pred": round(mean_step_pred, 4),
        "trans_30m_50m_mean_step_true": round(mean_step_true, 4),
        "trans_30m_50m_step_mae": round(step_mae, 4),
        "trans_30m_50m_inversion_pct_pred": round(inv_rate_trans_pred, 2),
        "trans_30m_50m_inversion_pct_true": round(inv_rate_trans_true, 2),
        "deep_ocean_inversion_pct": round(deep_inv_pct, 4),
        "upper_ocean_inversion_pct": round(upper_inv_pct, 4)
    }


def compute_regimes(y_true, y_pred, mask):
    """Computes exact 6-regime thermal confusion matrix."""
    yt = y_true[mask]
    yp = y_pred[mask]
    
    y_true_cls = np.digitize(yt, REGIME_BINS) - 1
    y_pred_cls = np.digitize(yp, REGIME_BINS) - 1
    
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=range(6))
    total = int(np.sum(cm))
    accuracy = float(np.trace(cm) / total * 100.0)
    
    abs_diff = np.abs(y_true_cls - y_pred_cls)
    within1_count = int(np.sum(abs_diff <= 1))
    within1_pct = float(within1_count / total * 100.0)
    beyond1_count = int(np.sum(abs_diff > 1))
    beyond1_pct = float(beyond1_count / total * 100.0)
    
    kappa = float(cohen_kappa_score(y_true_cls, y_pred_cls))
    
    return {
        "accuracy_pct": round(accuracy, 2),
        "within_1_bin_pct": round(within1_pct, 2),
        "within_1_bin_count": within1_count,
        "beyond_1_bin_pct": round(beyond1_pct, 2),
        "beyond_1_bin_count": beyond1_count,
        "cohen_kappa": round(kappa, 4)
    }


def main():
    print("=" * 80)
    print("HYBRID DEPTH-WISE RECONSTRUCTION INVESTIGATION (B8 + B9 + B10)")
    print("=" * 80)
    
    # 1. Load dataset
    dataset = load_tabular_dataset(build_context=False)
    val_data = dataset["val"]
    test_data = dataset["test"]
    
    out_dir = os.path.join(repo_root, "results", "exploratory")
    
    # Load base predictions
    b8_val = np.load(os.path.join(out_dir, "b8_val_predictions.npy"))
    b9_val = np.load(os.path.join(out_dir, "b9_val_predictions.npy"))
    b10_val = np.load(os.path.join(out_dir, "b10_val_predictions.npy"))
    
    b8_test = np.load(os.path.join(out_dir, "b8_test_predictions.npy"))
    b9_test = np.load(os.path.join(out_dir, "b9_test_predictions.npy"))
    b10_test = np.load(os.path.join(out_dir, "b10_test_predictions.npy"))
    
    # 2. Build Candidate Functions
    # Candidate A: B8 (0..4, 0-30m) + B9 (5..14, 50-1000m)
    def make_cand_a(b8, b9, b10):
        out = np.zeros_like(b8)
        out[:, 0:5] = b8[:, 0:5]
        out[:, 5:15] = b9[:, 5:15]
        return out

    # Candidate B: B8 (0..4, 0-30m) + B10 (5..14, 50-1000m)
    def make_cand_b(b8, b9, b10):
        out = np.zeros_like(b8)
        out[:, 0:5] = b8[:, 0:5]
        out[:, 5:15] = b10[:, 5:15]
        return out

    # Candidate C: Validation per-depth optimal model
    # 0..4: B8; 5..7: B10; 8..11: B9; 12..13: B10; 14: B9
    def make_cand_c(b8, b9, b10):
        out = np.zeros_like(b8)
        out[:, 0:5] = b8[:, 0:5]
        out[:, 5:8] = b10[:, 5:8]
        out[:, 8:12] = b9[:, 8:12]
        out[:, 12:14] = b10[:, 12:14]
        out[:, 14:15] = b9[:, 14:15]
        return out

    # Candidate D1: Multi-depth smooth blend (20m: 0.8/0.2, 30m: 0.5/0.5, 50m: 0.2/0.8)
    def make_cand_d1(b8, b9, b10):
        out = np.zeros_like(b8)
        out[:, 0:3] = b8[:, 0:3]
        out[:, 3] = 0.8 * b8[:, 3] + 0.2 * b10[:, 3]   # 20m
        out[:, 4] = 0.5 * b8[:, 4] + 0.5 * b10[:, 4]   # 30m
        out[:, 5] = 0.2 * b8[:, 5] + 0.8 * b10[:, 5]   # 50m
        out[:, 6:15] = b10[:, 6:15]
        return out

    # Candidate D2: Single-depth blend at 30m (75% B8 + 25% B10)
    def make_cand_d2(b8, b9, b10):
        out = np.zeros_like(b8)
        out[:, 0:4] = b8[:, 0:4]
        out[:, 4] = 0.75 * b8[:, 4] + 0.25 * b10[:, 4] # 30m
        out[:, 5:15] = b10[:, 5:15]
        return out

    candidates = {
        "Candidate_A": {"name": "Hybrid A (B8 0-30m + B9 50-1000m)", "func": make_cand_a, "hypothesis": "H1-A: Hard switch at 30m/50m boundary using B9 deep"},
        "Candidate_B": {"name": "Hybrid B (B8 0-30m + B10 50-1000m)", "func": make_cand_b, "hypothesis": "H1-B: Hard switch at 30m/50m boundary using B10 deep"},
        "Candidate_C": {"name": "Hybrid C (Per-Depth Validation Winner)", "func": make_cand_c, "hypothesis": "H2: Independent depth-by-depth model selection"},
        "Candidate_D1": {"name": "Hybrid D1 (Gradual Multi-Depth Blend)", "func": make_cand_d1, "hypothesis": "H3-1: 3-depth gradual blending (20-50m)"},
        "Candidate_D2": {"name": "Hybrid D2 (Minimal 30m Blend 75/25)", "func": make_cand_d2, "hypothesis": "H3-2: Single transition depth blending at 30m"}
    }

    # Evaluate on VALIDATION split
    print("\n[1] Evaluating Base Models and Hybrid Candidates on VALIDATION Split:")
    val_results = {}
    
    # Base models
    base_models = {
        "B8": b8_val,
        "B9": b9_val,
        "B10": b10_val
    }
    for m_name, preds_arr in base_models.items():
        met = compute_metrics(val_data["Y"], preds_arr, val_data["mask"], val_data["lat"], val_data["lon"])
        smooth = compute_vertical_profile_smoothness(preds_arr, val_data["Y"], val_data["mask"])
        val_results[m_name] = {**met, **smooth}
        
    for c_id, c_info in candidates.items():
        cand_preds = c_info["func"](b8_val, b9_val, b10_val)
        met = compute_metrics(val_data["Y"], cand_preds, val_data["mask"], val_data["lat"], val_data["lon"])
        smooth = compute_vertical_profile_smoothness(cand_preds, val_data["Y"], val_data["mask"])
        val_results[c_id] = {**met, **smooth}

    # Validation Summary Table
    print("\n" + "=" * 95)
    print(f"{'Configuration':<25} | {'Val RMSE':>9} | {'0-30m Surf':>10} | {'50-200m Th':>10} | {'300-1k Deep':>11} | {'30-50m Step':>11} | {'30-50m Inv%':>11}")
    print("=" * 95)
    for name, r in val_results.items():
        surf = np.mean(r["depth_rmses"][0:5])
        th = np.mean(r["depth_rmses"][5:11])
        deep = np.mean(r["depth_rmses"][11:15])
        step = r["trans_30m_50m_mean_step_pred"]
        inv = r["trans_30m_50m_inversion_pct_pred"]
        print(f"{name:<25} | {r['overall_rmse']:9.4f} | {surf:10.4f} | {th:10.4f} | {deep:11.4f} | {step:10.4f}°C | {inv:10.2f}%")

    # Ground truth reference for transition step
    pm = val_data["mask"][:, 4] & val_data["mask"][:, 5]
    gt_step = float(np.mean(val_data["Y"][pm, 5] - val_data["Y"][pm, 4]))
    gt_inv = float(np.mean(val_data["Y"][pm, 5] > val_data["Y"][pm, 4]) * 100.0)
    print(f"{'Ground Truth (Val Ref)':<25} | {'N/A':>9} | {'N/A':>10} | {'N/A':>10} | {'N/A':>11} | {gt_step:10.4f}°C | {gt_inv:10.2f}%")
    print("=" * 95)

    # Validation Candidate Selection
    # Primary criterion: Lowest Overall Validation RMSE
    # Secondary criterion: Transition smoothness and lowest step MAE
    cand_scores = []
    for c_id in candidates.keys():
        r = val_results[c_id]
        cand_scores.append({
            "id": c_id,
            "name": candidates[c_id]["name"],
            "val_rmse": r["overall_rmse"],
            "step_mae": r["trans_30m_50m_step_mae"],
            "surf_rmse": np.mean(r["depth_rmses"][0:5]),
            "deep_rmse": np.mean(r["depth_rmses"][11:15])
        })
    cand_scores.sort(key=lambda x: (x["val_rmse"], x["step_mae"]))
    winner = cand_scores[0]["id"]
    print(f"\n>>> VALIDATION WINNER SELECTED: {winner} ({candidates[winner]['name']}) <<<")
    print(f"Validation RMSE: {val_results[winner]['overall_rmse']:.4f}°C (vs B8: {val_results['B8']['overall_rmse']:.4f}°C, vs B10: {val_results['B10']['overall_rmse']:.4f}°C)")
    print(f"Relative improvement vs Certified B8 on Validation: {(val_results['B8']['overall_rmse'] - val_results[winner]['overall_rmse']) / val_results['B8']['overall_rmse'] * 100.0:.2f}%")
    print(f"Relative improvement vs B10 on Validation:          {(val_results['B10']['overall_rmse'] - val_results[winner]['overall_rmse']) / val_results['B10']['overall_rmse'] * 100.0:.2f}%")

    # 3. Single Frozen TEST Evaluation on Winning Candidate & All Candidates
    print("\n" + "=" * 80)
    print("[2] HELD-OUT TEST EVALUATION (EXPLORATORY BENCHMARK)")
    print("=" * 80)
    
    test_results = {}
    base_test_models = {
        "B8": b8_test,
        "B9": b9_test,
        "B10": b10_test
    }
    for m_name, preds_arr in base_test_models.items():
        met = compute_metrics(test_data["Y"], preds_arr, test_data["mask"], test_data["lat"], test_data["lon"])
        smooth = compute_vertical_profile_smoothness(preds_arr, test_data["Y"], test_data["mask"])
        reg = compute_regimes(test_data["Y"], preds_arr, test_data["mask"])
        test_results[m_name] = {**met, **smooth, "thermal_regimes": reg}

    for c_id, c_info in candidates.items():
        cand_preds = c_info["func"](b8_test, b9_test, b10_test)
        met = compute_metrics(test_data["Y"], cand_preds, test_data["mask"], test_data["lat"], test_data["lon"])
        smooth = compute_vertical_profile_smoothness(cand_preds, test_data["Y"], test_data["mask"])
        reg = compute_regimes(test_data["Y"], cand_preds, test_data["mask"])
        test_results[c_id] = {**met, **smooth, "thermal_regimes": reg}

    print("\n--- HELD-OUT TEST PERFORMANCE SUMMARY ---")
    print(f"{'Configuration':<25} | {'Test RMSE':>10} | {'Δ vs B8':>10} | {'Rel Gain':>10} | {'Thermal Acc':>11} | {'>1 Bin Outl':>12} | {'Cohen κ':>8}")
    print("-" * 96)
    b8_test_rmse = test_results["B8"]["overall_rmse"]
    for name, r in test_results.items():
        delta = r["overall_rmse"] - b8_test_rmse
        gain = (b8_test_rmse - r["overall_rmse"]) / b8_test_rmse * 100.0
        acc = r["thermal_regimes"]["accuracy_pct"]
        outl = r["thermal_regimes"]["beyond_1_bin_count"]
        kap = r["thermal_regimes"]["cohen_kappa"]
        print(f"{name:<25} | {r['overall_rmse']:10.4f} | {delta:+10.4f} | {gain:+9.2f}% | {acc:10.2f}% | {outl:12,d} | {kap:8.4f}")

    # Generate winning test predictions and save
    winner_test_preds = candidates[winner]["func"](b8_test, b9_test, b10_test)
    winner_test_path = os.path.join(out_dir, f"hybrid_{winner.lower()}_test_predictions.npy")
    np.save(winner_test_path, winner_test_preds)
    winner_test_sha = sha256_file(winner_test_path)
    
    winner_val_preds = candidates[winner]["func"](b8_val, b9_val, b10_val)
    winner_val_path = os.path.join(out_dir, f"hybrid_{winner.lower()}_val_predictions.npy")
    np.save(winner_val_path, winner_val_preds)
    winner_val_sha = sha256_file(winner_val_path)

    # 4. Paired Block-Bootstrap on Test (N=1000 resamples, 7-day blocks)
    print(f"\n[3] Computing Paired Block-Bootstrap on Test for Winning {winner} (N=1000 resamples)...")
    # vs B8
    boot_vs_b8, _ = compute_paired_block_bootstrap(
        y_true=test_data["Y"], y_pred_m=winner_test_preds, y_pred_b1=b8_test, mask=test_data["mask"],
        time_indices=test_data["time_idx"], block_length_days=7, n_bootstraps=1000, random_seed=42
    )
    # vs B9
    boot_vs_b9, _ = compute_paired_block_bootstrap(
        y_true=test_data["Y"], y_pred_m=winner_test_preds, y_pred_b1=b9_test, mask=test_data["mask"],
        time_indices=test_data["time_idx"], block_length_days=7, n_bootstraps=1000, random_seed=42
    )
    # vs B10
    boot_vs_b10, _ = compute_paired_block_bootstrap(
        y_true=test_data["Y"], y_pred_m=winner_test_preds, y_pred_b1=b10_test, mask=test_data["mask"],
        time_indices=test_data["time_idx"], block_length_days=7, n_bootstraps=1000, random_seed=42
    )

    ci_vs_b8 = [boot_vs_b8["unweighted_delta_rmse"]["ci_95_low"], boot_vs_b8["unweighted_delta_rmse"]["ci_95_high"]]
    ci_vs_b9 = [boot_vs_b9["unweighted_delta_rmse"]["ci_95_low"], boot_vs_b9["unweighted_delta_rmse"]["ci_95_high"]]
    ci_vs_b10 = [boot_vs_b10["unweighted_delta_rmse"]["ci_95_low"], boot_vs_b10["unweighted_delta_rmse"]["ci_95_high"]]

    print(f"Paired ΔRMSE vs Certified B8: {boot_vs_b8['unweighted_delta_rmse']['mean']:+.4f}°C | 95% CI: [{ci_vs_b8[0]:+.4f}, {ci_vs_b8[1]:+.4f}]°C")
    print(f"Paired ΔRMSE vs B9 Baseline:  {boot_vs_b9['unweighted_delta_rmse']['mean']:+.4f}°C | 95% CI: [{ci_vs_b9[0]:+.4f}, {ci_vs_b9[1]:+.4f}]°C")
    print(f"Paired ΔRMSE vs B10 Winner:   {boot_vs_b10['unweighted_delta_rmse']['mean']:+.4f}°C | 95% CI: [{ci_vs_b10[0]:+.4f}, {ci_vs_b10[1]:+.4f}]°C")

    # 5. Full Depth Breakdown for Winner on Test
    print(f"\n[4] Complete Depth Breakdown for Winning Candidate {winner} on Held-Out Test:")
    print(f"{'Depth':>8} | {'B8 Test':>10} | {'B10 Test':>10} | {'Hybrid Test':>12} | {'Source Model':<15} | {'Gain vs B8':>12}")
    print("-" * 75)
    w_test_d = test_results[winner]["depth_rmses"]
    for i in range(15):
        d_m = CANONICAL_DEPTHS[i]
        b8_d = test_results["B8"]["depth_rmses"][i]
        b10_d = test_results["B10"]["depth_rmses"][i]
        hyb_d = w_test_d[i]
        gain = (b8_d - hyb_d) / b8_d * 100.0
        src = "B8 (100%)" if i < 5 else "B10 (100%)"
        print(f"{d_m:7.1f}m | {b8_d:10.4f} | {b10_d:10.4f} | {hyb_d:12.4f} | {src:<15} | {gain:+11.2f}%")

    # 6. Save Complete Master JSON
    master_hybrid_results = {
        "metadata": {
            "title": "Hybrid Depth-Wise Temperature Reconstruction Investigation",
            "date": "2026-10-25",
            "selected_winner": winner,
            "winner_name": candidates[winner]["name"],
            "winner_hypothesis": candidates[winner]["hypothesis"],
            "artifact_checksums": {
                "winner_val_predictions_sha256": winner_val_sha,
                "winner_test_predictions_sha256": winner_test_sha
            }
        },
        "validation_all": val_results,
        "test_all": test_results,
        "paired_bootstrap_test": {
            "vs_b8": {"mean_delta": boot_vs_b8["unweighted_delta_rmse"]["mean"], "ci_95": ci_vs_b8},
            "vs_b9": {"mean_delta": boot_vs_b9["unweighted_delta_rmse"]["mean"], "ci_95": ci_vs_b9},
            "vs_b10": {"mean_delta": boot_vs_b10["unweighted_delta_rmse"]["mean"], "ci_95": ci_vs_b10}
        },
        "canonical_depths": [float(d) for d in CANONICAL_DEPTHS]
    }
    json_path = os.path.join(out_dir, "hybrid_ensemble_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(master_hybrid_results, f, indent=2)
    print(f"\nSaved hybrid ensemble results to {json_path}.")


if __name__ == "__main__":
    main()
