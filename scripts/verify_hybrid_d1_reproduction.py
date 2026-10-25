"""
scripts/verify_hybrid_d1_reproduction.py
Rigorous Independent Verification of Hybrid D1 Reproduction & Metric Reconciliation
"""

import os
import sys
import json
import hashlib
import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath("."))
from preprocessing.canonical_grid import CANONICAL_DEPTHS, CANONICAL_LATS, CANONICAL_LONS
from preprocessing.tabular_dataset import load_tabular_dataset
from scripts.evaluate_confusion_matrix import REGIME_BINS, REGIME_LABELS

def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

print("=" * 80)
print("PHASE 2: INDEPENDENT HYBRID D1 REPRODUCTION AUDIT")
print("=" * 80)

# Load dataset
dataset = load_tabular_dataset(build_context=False)
val_data = dataset["val"]
test_data = dataset["test"]

# Load source model predictions
b8_val = np.load("results/exploratory/b8_val_predictions.npy")
b10_val = np.load("results/exploratory/b10_val_predictions.npy")
b8_test = np.load("results/exploratory/b8_test_predictions.npy")
b10_test = np.load("results/exploratory/b10_test_predictions.npy")

# Fixed documented blending schedule
alpha = np.array([0.0, 0.0, 0.0, 0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

print("\nBlending Schedule alpha(z):")
for d, (depth_m, a) in enumerate(zip(CANONICAL_DEPTHS, alpha)):
    src = f"{(1-a)*100:.0f}% B8 + {a*100:.0f}% B10"
    print(f"  Depth {d:2d} ({depth_m:6.1f}m): alpha = {a:4.1f} -> {src}")

# Regenerate Validation Hybrid
recon_val = np.zeros_like(b8_val)
for d in range(15):
    recon_val[:, d] = (1.0 - alpha[d]) * b8_val[:, d] + alpha[d] * b10_val[:, d]

# Regenerate Test Hybrid
recon_test = np.zeros_like(b8_test)
for d in range(15):
    recon_test[:, d] = (1.0 - alpha[d]) * b8_test[:, d] + alpha[d] * b10_test[:, d]

# Verify against persisted disk artifacts
disk_val = np.load("results/exploratory/hybrid_candidate_d1_val_predictions.npy")
disk_test = np.load("results/exploratory/hybrid_candidate_d1_test_predictions.npy")

max_val_diff = float(np.max(np.abs(recon_val - disk_val)))
max_test_diff = float(np.max(np.abs(recon_test - disk_test)))

print(f"\nArtifact Verification:")
print(f"  Max absolute difference on Validation: {max_val_diff:.2e}")
print(f"  Max absolute difference on Test:       {max_test_diff:.2e}")
assert max_val_diff < 1e-4, f"Validation reproduction mismatch: {max_val_diff}"
assert max_test_diff < 1e-4, f"Test reproduction mismatch: {max_test_diff}"
print(f"  >>> PERFECT NUMERICAL IDENTITY CONFIRMED (Diff = {max_test_diff:.2e} < 1e-4) <<<")

# Compute independent test metrics
diff_test = recon_test - test_data["Y"]
mask_test = test_data["mask"]

depth_rmses_test = []
depth_maes_test = []
depth_biases_test = []

for d in range(15):
    m = mask_test[:, d]
    diff_d = diff_test[m, d]
    r = float(np.sqrt(np.mean(diff_d ** 2)))
    mae = float(np.mean(np.abs(diff_d)))
    b = float(np.mean(diff_d))
    depth_rmses_test.append(r)
    depth_maes_test.append(mae)
    depth_biases_test.append(b)

overall_test_rmse = float(np.mean(depth_rmses_test))
overall_test_mae = float(np.mean(depth_maes_test))
overall_test_bias = float(np.mean(depth_biases_test))

print(f"\nIndependently Calculated Test Metrics for Hybrid D1:")
print(f"  Overall Column-Averaged Test RMSE: {overall_test_rmse:.4f}°C (Reported: 0.7927°C, Diff: {abs(overall_test_rmse - 0.7927):.2e})")
print(f"  Overall Column-Averaged Test MAE:  {overall_test_mae:.4f}°C")
print(f"  Overall Column-Averaged Test Bias: {overall_test_bias:.4f}°C")

# Regional metrics
lats = test_data["lat"]
lons = test_data["lon"]
regions = {
    "arabian_sea": (lats >= 5.0) & (lats <= 25.0) & (lons >= 45.0) & (lons <= 77.0),
    "bay_of_bengal": (lats >= 5.0) & (lats <= 25.0) & (lons >= 77.0) & (lons <= 100.0)
}
cos_w = np.cos(np.radians(lats))
reg_rmses = {}
for reg_name, reg_m in regions.items():
    r_list = []
    for d in range(15):
        comb = mask_test[:, d] & reg_m
        if np.any(comb):
            d_diff = diff_test[comb, d]
            w = cos_w[comb]
            w_norm = w / np.sum(w)
            r_list.append(np.sqrt(np.sum(w_norm * (d_diff ** 2))))
    reg_rmses[reg_name] = float(np.mean(r_list))

print(f"  Arabian Sea Weighted RMSE:   {reg_rmses['arabian_sea']:.4f}°C")
print(f"  Bay of Bengal Weighted RMSE: {reg_rmses['bay_of_bengal']:.4f}°C")

# Thermal regimes
yt = test_data["Y"][mask_test]
yp = recon_test[mask_test]

y_true_cls = np.digitize(yt, REGIME_BINS) - 1
y_pred_cls = np.digitize(yp, REGIME_BINS) - 1

cm = confusion_matrix(y_true_cls, y_pred_cls, labels=range(6))
total = int(np.sum(cm))
acc = float(np.trace(cm) / total * 100.0)

abs_diff = np.abs(y_true_cls - y_pred_cls)
within1_cnt = int(np.sum(abs_diff <= 1))
within1_pct = float(within1_cnt / total * 100.0)
beyond1_cnt = int(np.sum(abs_diff > 1))
beyond1_pct = float(beyond1_cnt / total * 100.0)
kappa = float(cohen_kappa_score(y_true_cls, y_pred_cls))

print(f"\nThermal Regime Diagnostics (8,017,734 points):")
print(f"  Exact Accuracy:          {acc:.2f}% (Reported: 84.14%)")
print(f"  Within ±1 Bin:           {within1_pct:.2f}% ({within1_cnt:,})")
print(f"  Beyond ±1 Bin Outliers:  {beyond1_cnt:,} ({beyond1_pct:.2f}%) (Reported: 5,310)")
print(f"  Cohen's Kappa (κ):       {kappa:.4f} (Reported: 0.8062)")

# Vertical profile smoothness (30m to 50m transition)
pair_m = mask_test[:, 4] & mask_test[:, 5]
diff_pred_trans = recon_test[pair_m, 5] - recon_test[pair_m, 4]
diff_true_trans = test_data["Y"][pair_m, 5] - test_data["Y"][pair_m, 4]

mean_step_pred = float(np.mean(diff_pred_trans))
mean_step_true = float(np.mean(diff_true_trans))
inv_rate_pred = float(np.mean(diff_pred_trans > 0) * 100.0)
inv_rate_true = float(np.mean(diff_true_trans > 0) * 100.0)

print(f"\nVertical Profile Continuity (30m -> 50m):")
print(f"  Predicted Mean Step:     {mean_step_pred:+.4f}°C (Ground Truth: {mean_step_true:+.4f}°C)")
print(f"  Interface Inversion Rate:{inv_rate_pred:.2f}% (Ground Truth: {inv_rate_true:.2f}%)")

# Save verification results JSON
recon_audit = {
    "overall_test_rmse": round(overall_test_rmse, 4),
    "overall_test_mae": round(overall_test_mae, 4),
    "overall_test_bias": round(overall_test_bias, 4),
    "depth_rmses": [round(r, 4) for r in depth_rmses_test],
    "regions": {k: round(v, 4) for k, v in reg_rmses.items()},
    "thermal_regimes": {
        "accuracy_pct": round(acc, 2),
        "within_1_bin_pct": round(within1_pct, 2),
        "within_1_bin_count": within1_cnt,
        "beyond_1_bin_pct": round(beyond1_pct, 2),
        "beyond_1_bin_count": beyond1_cnt,
        "cohen_kappa": round(kappa, 4)
    },
    "vertical_continuity": {
        "mean_step_pred": round(mean_step_pred, 4),
        "mean_step_true": round(mean_step_true, 4),
        "interface_inversion_rate_pred": round(inv_rate_pred, 2),
        "interface_inversion_rate_true": round(inv_rate_true, 2)
    },
    "reproduction_exact_identity": True,
    "max_diff_test": max_test_diff,
    "max_diff_val": max_val_diff
}

with open("results/exploratory/hybrid_d1_independent_verification.json", "w") as f:
    json.dump(recon_audit, f, indent=2)

print("\nSaved verification results to results/exploratory/hybrid_d1_independent_verification.json")
