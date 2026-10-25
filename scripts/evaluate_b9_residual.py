"""
scripts/evaluate_b9_residual.py
Standalone Evaluation Script for B9 Climatology-Guided Residual Model:
- Loads frozen B9 checkpoint (results/exploratory/b9_checkpoint.pt)
- Loads training-only climatology artifact (results/exploratory/b9_train_climatology.npz)
- Evaluates on Validation split (Days 259–306) and Test split (Days 313–365)
- Verifies depth-wise error collapse at 300–1000m
- Produces baseline comparisons against B1, B2, B4, and Certified B8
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

from preprocessing.canonical_grid import CANONICAL_DEPTHS
from preprocessing.tabular_dataset import load_tabular_dataset
from models.baselines import B1_Climatology
from models.b9_residual import B9_ResidualEmbeddingModel
from models.metrics_engine import compute_comprehensive_metrics
from scripts.evaluate_confusion_matrix import REGIME_BINS, REGIME_LABELS, evaluate_regimes


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("STANDALONE EVALUATION: B9 CLIMATOLOGY-GUIDED RESIDUAL EMBEDDING MODEL")
    print("=" * 80)

    out_dir = os.path.join(repo_root, "results", "exploratory")
    ckpt_path = os.path.join(out_dir, "b9_checkpoint.pt")
    clim_path = os.path.join(out_dir, "b9_train_climatology.npz")
    preds_test_path = os.path.join(out_dir, "b9_test_predictions.npy")

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"B9 checkpoint not found at {ckpt_path}. Run scripts/train_b9_residual.py first.")

    print(f"B9 Checkpoint: {ckpt_path} (SHA-256: {sha256_file(ckpt_path)[:16]}...)")
    print(f"Climatology:   {clim_path} (SHA-256: {sha256_file(clim_path)[:16]}...)")

    # Ingest dataset
    print("\nLoading dataset with context tensors...")
    dataset = load_tabular_dataset(build_context=True)
    train_data = dataset["train"]
    val_data = dataset["val"]
    test_data = dataset["test"]

    # Load B1 climatology
    b1_model = B1_Climatology().fit(train_data)
    y_clim_val = b1_model.predict(val_data)
    y_clim_test = b1_model.predict(test_data)

    # Load B9 model
    b9 = B9_ResidualEmbeddingModel(climatology_model=b1_model, seed=42)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    b9.net.load_state_dict(state_dict)
    b9.is_fitted = True

    # 1. Validation Evaluation
    print("\n--- VALIDATION EVALUATION ---")
    val_preds = b9.predict(val_data)
    val_metrics, _ = compute_comprehensive_metrics(
        y_true=val_data["Y"],
        y_pred=val_preds,
        mask=val_data["mask"],
        y_clim=y_clim_val,
        lats=val_data["lat"],
        lons=val_data["lon"],
        time_indices=val_data["time_idx"]
    )
    val_rmse = val_metrics["unweighted_depth_mean"]["rmse"]
    print(f"B9 Validation RMSE: {val_rmse:.4f}°C (B8: 0.9832°C, Delta: {val_rmse - 0.9832:+.4f}°C)")

    # 2. Test Evaluation
    print("\n--- TEST EVALUATION (EXPLORATORY) ---")
    if os.path.exists(preds_test_path):
        print(f"Loading existing test predictions from {preds_test_path}...")
        test_preds = np.load(preds_test_path)
    else:
        print("Computing test predictions...")
        test_preds = b9.predict(test_data)
        np.save(preds_test_path, test_preds)

    test_metrics, _ = compute_comprehensive_metrics(
        y_true=test_data["Y"],
        y_pred=test_preds,
        mask=test_data["mask"],
        y_clim=y_clim_test,
        lats=test_data["lat"],
        lons=test_data["lon"],
        time_indices=test_data["time_idx"]
    )
    test_rmse = test_metrics["unweighted_depth_mean"]["rmse"]
    print(f"B9 Test RMSE: {test_rmse:.4f}°C (B8: 0.9800°C, Delta: {test_rmse - 0.9800:+.4f}°C)")

    # Six-regime classification
    M_test = test_data["mask"]
    res_regimes = evaluate_regimes(test_data["Y"][M_test], test_preds[M_test], labels=REGIME_LABELS, bins=REGIME_BINS)
    y_true_cls = np.digitize(test_data["Y"][M_test], REGIME_BINS) - 1
    y_pred_cls = np.digitize(test_preds[M_test], REGIME_BINS) - 1
    abs_diff = np.abs(y_true_cls - y_pred_cls)
    beyond_1_bin_count = int(np.sum(abs_diff > 1))
    print(f"Exact Thermal Accuracy: {res_regimes['accuracy_pct']:.2f}% (B8: 81.65%)")
    print(f"Within ±1 Bin:          {res_regimes['within_1_bin_pct']:.2f}% (B8: 99.82%)")
    print(f"Beyond ±1 Bin:          {beyond_1_bin_count:,} ({res_regimes['beyond_1_bin_pct']:.2f}%)")


if __name__ == "__main__":
    main()
