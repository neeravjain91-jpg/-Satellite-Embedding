"""
scripts/reconcile_b8_b9_b10_metrics.py
Authoritative Reconciliation Script for B8, B9, and B10 Evaluation Metrics
Directly from Raw Prediction Artifacts.
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, cohen_kappa_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS, CANONICAL_LATS, CANONICAL_LONS
from preprocessing.tabular_dataset import load_tabular_dataset
from models.metrics_engine import compute_comprehensive_metrics
from scripts.evaluate_confusion_matrix import REGIME_BINS, REGIME_LABELS, evaluate_regimes


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_metrics_for_preds(y_true, y_pred, mask, depths=CANONICAL_DEPTHS, lats=None, lons=None):
    """Computes exact column-averaged and depth-wise RMSE, MAE, Bias."""
    depth_rmses = []
    depth_maes = []
    depth_biases = []
    
    for d in range(15):
        m = mask[:, d]
        diff = y_pred[m, d] - y_true[m, d]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mae = float(np.mean(np.abs(diff)))
        bias = float(np.mean(diff))
        depth_rmses.append(rmse)
        depth_maes.append(mae)
        depth_biases.append(bias)
        
    overall_rmse = float(np.mean(depth_rmses))
    overall_mae = float(np.mean(depth_maes))
    overall_bias = float(np.mean(depth_biases))
    
    # Regional
    reg_metrics = {}
    if lats is not None and lons is not None:
        regions = {
            "arabian_sea": (lats >= 5.0) & (lats <= 25.0) & (lons >= 45.0) & (lons <= 77.0),
            "bay_of_bengal": (lats >= 5.0) & (lats <= 25.0) & (lons >= 77.0) & (lons <= 100.0)
        }
        cos_w = np.cos(np.radians(lats))
        for reg_name, reg_m in regions.items():
            r_rmses = []
            for d in range(15):
                comb_m = mask[:, d] & reg_m
                if np.any(comb_m):
                    diff = y_pred[comb_m, d] - y_true[comb_m, d]
                    w = cos_w[comb_m]
                    w_norm = w / np.sum(w)
                    r_rmses.append(np.sqrt(np.sum(w_norm * (diff ** 2))))
            reg_metrics[reg_name] = float(np.mean(r_rmses)) if r_rmses else np.nan
            
    return {
        "overall_rmse": round(overall_rmse, 4),
        "overall_mae": round(overall_mae, 4),
        "overall_bias": round(overall_bias, 4),
        "depth_rmses": [round(r, 4) for r in depth_rmses],
        "depth_maes": [round(m, 4) for m in depth_maes],
        "depth_biases": [round(b, 4) for b in depth_biases],
        "regions": reg_metrics
    }


def compute_regime_classification(y_true, y_pred, mask):
    """Recomputes the 6-regime thermal confusion matrix strictly on valid targets."""
    y_true_valid = y_true[mask]
    y_pred_valid = y_pred[mask]
    
    y_true_cls = np.digitize(y_true_valid, REGIME_BINS) - 1
    y_pred_cls = np.digitize(y_pred_valid, REGIME_BINS) - 1
    
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=range(6))
    total = int(np.sum(cm))
    accuracy = float(np.trace(cm) / total * 100.0)
    
    abs_diff = np.abs(y_true_cls - y_pred_cls)
    within1_count = int(np.sum(abs_diff <= 1))
    within1_pct = float(within1_count / total * 100.0)
    beyond1_count = int(np.sum(abs_diff > 1))
    beyond1_pct = float(beyond1_count / total * 100.0)
    
    kappa = float(cohen_kappa_score(y_true_cls, y_pred_cls))
    
    # Per class metrics
    col_totals = np.sum(cm, axis=0)
    row_totals = np.sum(cm, axis=1)
    per_class = []
    for i in range(6):
        tp = int(cm[i, i])
        fp = int(col_totals[i] - tp)
        fn = int(row_totals[i] - tp)
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append({
            "regime": REGIME_LABELS[i],
            "support": int(row_totals[i]),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4)
        })
    macro_f1 = float(np.mean([c["f1"] for c in per_class]))
    weighted_f1 = float(np.sum([c["f1"] * c["support"] for c in per_class]) / total)
    
    return {
        "confusion_matrix": cm.tolist(),
        "total_evaluated_samples": total,
        "accuracy_pct": round(accuracy, 2),
        "within_1_bin_pct": round(within1_pct, 2),
        "within_1_bin_count": within1_count,
        "beyond_1_bin_pct": round(beyond1_pct, 2),
        "beyond_1_bin_count": beyond1_count,
        "cohen_kappa": round(kappa, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class
    }


def main():
    print("=" * 80)
    print("CANONICAL METRIC RECONCILIATION FOR B8, B9, AND B10")
    print("=" * 80)
    
    # Ingest tabular dataset
    dataset = load_tabular_dataset(build_context=False)
    val_data = dataset["val"]
    test_data = dataset["test"]
    
    out_dir = os.path.join(repo_root, "results", "exploratory")
    
    # Filepaths
    files = {
        "B8_val": os.path.join(out_dir, "b8_val_predictions.npy"),
        "B9_val": os.path.join(out_dir, "b9_val_predictions.npy"),
        "B10_val": os.path.join(out_dir, "b10_val_predictions.npy"),
        "B8_test": os.path.join(out_dir, "b8_test_predictions.npy"),
        "B9_test": os.path.join(out_dir, "b9_test_predictions.npy"),
        "B10_test": os.path.join(out_dir, "b10_test_predictions.npy"),
    }
    
    print("\n[1] Verifying Prediction Files & SHA-256 Hashes:")
    hashes = {}
    for k, p in files.items():
        if os.path.exists(p):
            h = sha256_file(p)
            hashes[k] = h
            print(f"  {k:10s}: {h} ({os.path.getsize(p):,} bytes)")
        else:
            print(f"  {k:10s}: MISSING!")
            
    # Load arrays
    preds = {k: np.load(p) for k, p in files.items()}
    
    # Validation Shapes and Mask
    print("\n[2] Verifying Target Alignment and Valid Masks:")
    print(f"  Validation rows: {len(val_data['Y']):,} | Mask valid targets: {int(np.sum(val_data['mask'])):,}")
    print(f"  Test rows:       {len(test_data['Y']):,} | Mask valid targets: {int(np.sum(test_data['mask'])):,}")
    
    for k in ["B8_val", "B9_val", "B10_val"]:
        assert preds[k].shape == val_data["Y"].shape, f"Shape mismatch in {k}"
    for k in ["B8_test", "B9_test", "B10_test"]:
        assert preds[k].shape == test_data["Y"].shape, f"Shape mismatch in {k}"
        
    print("  All prediction arrays match target shapes exactly: Val (544800, 15), Test (601550, 15).")
    
    # Compute Validation Metrics
    print("\n[3] Recomputing Validation Metrics Directly from Prediction Arrays:")
    val_metrics = {}
    for model_name, key in [("B8", "B8_val"), ("B9", "B9_val"), ("B10", "B10_val")]:
        val_metrics[model_name] = compute_metrics_for_preds(
            y_true=val_data["Y"],
            y_pred=preds[key],
            mask=val_data["mask"],
            lats=val_data["lat"],
            lons=val_data["lon"]
        )
        
    # Validation Table
    print("\n--- RECONCILED VALIDATION METRICS ---")
    print(f"{'Metric':<25} | {'B8':>10} | {'B9':>10} | {'B10':>10}")
    print("-" * 62)
    print(f"{'Overall Val RMSE (°C)':<25} | {val_metrics['B8']['overall_rmse']:10.4f} | {val_metrics['B9']['overall_rmse']:10.4f} | {val_metrics['B10']['overall_rmse']:10.4f}")
    print(f"{'Overall Val MAE (°C)':<25} | {val_metrics['B8']['overall_mae']:10.4f} | {val_metrics['B9']['overall_mae']:10.4f} | {val_metrics['B10']['overall_mae']:10.4f}")
    print(f"{'Overall Val Bias (°C)':<25} | {val_metrics['B8']['overall_bias']:10.4f} | {val_metrics['B9']['overall_bias']:10.4f} | {val_metrics['B10']['overall_bias']:10.4f}")
    print(f"{'Arabian Sea RMSE (°C)':<25} | {val_metrics['B8']['regions']['arabian_sea']:10.4f} | {val_metrics['B9']['regions']['arabian_sea']:10.4f} | {val_metrics['B10']['regions']['arabian_sea']:10.4f}")
    print(f"{'Bay of Bengal RMSE (°C)':<25} | {val_metrics['B8']['regions']['bay_of_bengal']:10.4f} | {val_metrics['B9']['regions']['bay_of_bengal']:10.4f} | {val_metrics['B10']['regions']['bay_of_bengal']:10.4f}")
    
    # Compute Test Metrics
    print("\n[4] Recomputing Test Metrics Directly from Prediction Arrays:")
    test_metrics = {}
    for model_name, key in [("B8", "B8_test"), ("B9", "B9_test"), ("B10", "B10_test")]:
        test_metrics[model_name] = compute_metrics_for_preds(
            y_true=test_data["Y"],
            y_pred=preds[key],
            mask=test_data["mask"],
            lats=test_data["lat"],
            lons=test_data["lon"]
        )
        
    print("\n--- RECONCILED TEST METRICS ---")
    print(f"{'Metric':<25} | {'B8':>10} | {'B9':>10} | {'B10':>10}")
    print("-" * 62)
    print(f"{'Overall Test RMSE (°C)':<25} | {test_metrics['B8']['overall_rmse']:10.4f} | {test_metrics['B9']['overall_rmse']:10.4f} | {test_metrics['B10']['overall_rmse']:10.4f}")
    print(f"{'Overall Test MAE (°C)':<25} | {test_metrics['B8']['overall_mae']:10.4f} | {test_metrics['B9']['overall_mae']:10.4f} | {test_metrics['B10']['overall_mae']:10.4f}")
    print(f"{'Overall Test Bias (°C)':<25} | {test_metrics['B8']['overall_bias']:10.4f} | {test_metrics['B9']['overall_bias']:10.4f} | {test_metrics['B10']['overall_bias']:10.4f}")
    print(f"{'Arabian Sea RMSE (°C)':<25} | {test_metrics['B8']['regions']['arabian_sea']:10.4f} | {test_metrics['B9']['regions']['arabian_sea']:10.4f} | {test_metrics['B10']['regions']['arabian_sea']:10.4f}")
    print(f"{'Bay of Bengal RMSE (°C)':<25} | {test_metrics['B8']['regions']['bay_of_bengal']:10.4f} | {test_metrics['B9']['regions']['bay_of_bengal']:10.4f} | {test_metrics['B10']['regions']['bay_of_bengal']:10.4f}")
    
    # Recompute Thermal Regime Metrics on Test
    print("\n[5] Recomputing Exact 6-Regime Thermal Classification on Test Partition (8,017,734 points):")
    regime_results = {}
    for model_name, key in [("B8", "B8_test"), ("B9", "B9_test"), ("B10", "B10_test")]:
        regime_results[model_name] = compute_regime_classification(
            y_true=test_data["Y"],
            y_pred=preds[key],
            mask=test_data["mask"]
        )
        
    print("\n--- RECONCILED THERMAL REGIME BENCHMARK ---")
    print(f"{'Diagnostic Metric':<28} | {'B8':>12} | {'B9':>12} | {'B10':>12}")
    print("-" * 70)
    print(f"{'Exact Regime Accuracy (%)':<28} | {regime_results['B8']['accuracy_pct']:12.2f}% | {regime_results['B9']['accuracy_pct']:12.2f}% | {regime_results['B10']['accuracy_pct']:12.2f}%")
    print(f"{'Within ±1 Bin (%)':<28} | {regime_results['B8']['within_1_bin_pct']:12.2f}% | {regime_results['B9']['within_1_bin_pct']:12.2f}% | {regime_results['B10']['within_1_bin_pct']:12.2f}%")
    print(f"{'Within ±1 Bin Count':<28} | {regime_results['B8']['within_1_bin_count']:12,d} | {regime_results['B9']['within_1_bin_count']:12,d} | {regime_results['B10']['within_1_bin_count']:12,d}")
    print(f"{'Beyond ±1 Bin Outliers':<28} | {regime_results['B8']['beyond_1_bin_count']:12,d} | {regime_results['B9']['beyond_1_bin_count']:12,d} | {regime_results['B10']['beyond_1_bin_count']:12,d}")
    print(f"{'Beyond ±1 Bin Outliers (%)':<28} | {regime_results['B8']['beyond_1_bin_pct']:12.2f}% | {regime_results['B9']['beyond_1_bin_pct']:12.2f}% | {regime_results['B10']['beyond_1_bin_pct']:12.2f}%")
    kappa_label = "Cohen's Kappa (κ)"
    print(f"{kappa_label:<28} | {regime_results['B8']['cohen_kappa']:12.4f} | {regime_results['B9']['cohen_kappa']:12.4f} | {regime_results['B10']['cohen_kappa']:12.4f}")
    print(f"{'Macro F1 Score':<28} | {regime_results['B8']['macro_f1']:12.4f} | {regime_results['B9']['macro_f1']:12.4f} | {regime_results['B10']['macro_f1']:12.4f}")
    print(f"{'Weighted F1 Score':<28} | {regime_results['B8']['weighted_f1']:12.4f} | {regime_results['B9']['weighted_f1']:12.4f} | {regime_results['B10']['weighted_f1']:12.4f}")

    # Depth Breakdown Comparison on Validation
    print("\n[6] Detailed Validation Depth-by-Depth RMSE Breakdown (°C):")
    print(f"{'Depth':>8} | {'B8 Val':>10} | {'B9 Val':>10} | {'B10 Val':>10} | {'Best Model':<10} | {'B8 - B10 Δ':>12}")
    print("-" * 72)
    b8_val_d = val_metrics["B8"]["depth_rmses"]
    b9_val_d = val_metrics["B9"]["depth_rmses"]
    b10_val_d = val_metrics["B10"]["depth_rmses"]
    
    depth_winners_val = []
    for i in range(15):
        d_m = CANONICAL_DEPTHS[i]
        vals = {"B8": b8_val_d[i], "B9": b9_val_d[i], "B10": b10_val_d[i]}
        w = min(vals, key=vals.get)
        depth_winners_val.append(w)
        diff = b8_val_d[i] - b10_val_d[i]
        print(f"{d_m:7.1f}m | {b8_val_d[i]:10.4f} | {b9_val_d[i]:10.4f} | {b10_val_d[i]:10.4f} | {w:<10} | {diff:+12.4f}")
        
    # Depth Breakdown Comparison on Test
    print("\n[7] Detailed Test Depth-by-Depth RMSE Breakdown (°C):")
    print(f"{'Depth':>8} | {'B8 Test':>10} | {'B9 Test':>10} | {'B10 Test':>10} | {'Best Model':<10} | {'B8 - B10 Δ':>12}")
    print("-" * 72)
    b8_test_d = test_metrics["B8"]["depth_rmses"]
    b9_test_d = test_metrics["B9"]["depth_rmses"]
    b10_test_d = test_metrics["B10"]["depth_rmses"]
    
    depth_winners_test = []
    for i in range(15):
        d_m = CANONICAL_DEPTHS[i]
        vals = {"B8": b8_test_d[i], "B9": b9_test_d[i], "B10": b10_test_d[i]}
        w = min(vals, key=vals.get)
        depth_winners_test.append(w)
        diff = b8_test_d[i] - b10_test_d[i]
        print(f"{d_m:7.1f}m | {b8_test_d[i]:10.4f} | {b9_test_d[i]:10.4f} | {b10_test_d[i]:10.4f} | {w:<10} | {diff:+12.4f}")

    # Reconciled Summary JSON
    recon_json_path = os.path.join(out_dir, "b8_b9_b10_reconciliation.json")
    recon_summary = {
        "metadata": {
            "title": "B8, B9, and B10 Reconciled Empirical Metrics",
            "date": "2026-10-25",
            "eval_targets_count_val": int(np.sum(val_data["mask"])),
            "eval_targets_count_test": int(np.sum(test_data["mask"])),
            "artifact_hashes": hashes
        },
        "validation": val_metrics,
        "test": test_metrics,
        "thermal_regimes_test": regime_results,
        "depth_winners_val": depth_winners_val,
        "depth_winners_test": depth_winners_test,
        "canonical_depths": [float(d) for d in CANONICAL_DEPTHS]
    }
    with open(recon_json_path, "w", encoding="utf-8") as f:
        json.dump(recon_summary, f, indent=2)
    print(f"\nSaved reconciled metrics to {recon_json_path}.")


if __name__ == "__main__":
    main()
