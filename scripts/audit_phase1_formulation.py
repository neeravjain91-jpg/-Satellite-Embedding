"""
scripts/audit_phase1_formulation.py
Phase 1: Verification of B9 Baseline & Depth Variance Audit
- Proves numerical equivalence of masked residual MSE vs absolute MSE
- Audits empirical target standard deviations sigma(Y) and sigma(Delta_Y) across training data
- Examines gradient scaling across depths under unweighted MSE
- Audits existence of subsurface salinity in the dataset
- Audits frequency of natural physical temperature inversions in the North Indian Ocean
"""

import os
import sys
import json
import numpy as np
import torch

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS
from preprocessing.tabular_dataset import load_tabular_dataset
from models.baselines import B1_Climatology, masked_mse_loss

def run_phase1_audit():
    print("=" * 75)
    print("PHASE 1: B9 FORMULATION VERIFICATION & DEPTH VARIANCE AUDIT")
    print("=" * 75)
    
    # 1. Load dataset (tabular only, no context tensors needed for variance audit)
    print("\n[1] Ingesting tabular dataset...")
    dataset = load_tabular_dataset(build_context=False)
    train_data = dataset["train"]
    val_data = dataset["val"]
    test_data = dataset["test"]
    
    Y_train = train_data["Y"]
    M_train = train_data["mask"]
    
    # 2. Fit training-only climatology
    print("\n[2] Computing training climatology...")
    b1 = B1_Climatology().fit(train_data)
    y_clim_train = b1.predict(train_data)
    Delta_Y_train = Y_train - y_clim_train
    
    # 3. Numerical Proof of Loss Equivalence
    print("\n[3] Testing mathematical equivalence of residual MSE vs absolute MSE...")
    # Synthetic predictions in residual space
    np.random.seed(42)
    sample_sub = np.random.choice(len(Y_train), size=1000, replace=False)
    
    y_true_sample = torch.tensor(Y_train[sample_sub], dtype=torch.float32)
    m_sample = torch.tensor(M_train[sample_sub], dtype=torch.bool)
    y_clim_sample = torch.tensor(y_clim_train[sample_sub], dtype=torch.float32)
    
    # Simulated model output delta_y_hat
    delta_y_hat = torch.randn_like(y_true_sample) * 0.5
    delta_y_true = y_true_sample - y_clim_sample
    
    # Absolute reconstruction
    y_hat_abs = y_clim_sample + delta_y_hat
    
    loss_residual = masked_mse_loss(delta_y_hat, delta_y_true, m_sample)
    loss_absolute = masked_mse_loss(y_hat_abs, y_true_sample, m_sample)
    
    diff = abs(loss_residual.item() - loss_absolute.item())
    print(f"  Residual Loss MSE(delta_y_hat, delta_y_true): {loss_residual.item():.8f}")
    print(f"  Absolute Loss MSE(y_hat_abs, y_true):          {loss_absolute.item():.8f}")
    print(f"  Absolute Difference:                           {diff:.2e}")
    assert diff < 1e-6, "Mathematical equivalence failed!"
    print("  -> CONFIRMED: Residual-space MSE and Absolute MSE are mathematically identical for a fixed reference.")
    
    # 4. Variance and Standard Deviation Audit Across Depths
    print("\n[4] Auditing Training Target Variances across 15 Canonical Depths:")
    print(f"{'Depth':>8} | {'sigma(Y) [Raw]':>15} | {'sigma(dY) [Res]':>16} | {'Var(dY) [MSE]':>14} | {'Grad Ratio (75m/d)':>18}")
    print("-" * 80)
    
    sigma_raw = []
    sigma_res = []
    var_res = []
    
    for d, depth in enumerate(CANONICAL_DEPTHS):
        m_d = M_train[:, d]
        y_valid = Y_train[m_d, d]
        dy_valid = Delta_Y_train[m_d, d]
        
        s_raw = float(np.std(y_valid))
        s_res = float(np.std(dy_valid))
        v_res = float(np.var(dy_valid))
        
        sigma_raw.append(s_raw)
        sigma_res.append(s_res)
        var_res.append(v_res)
        
    var_75m = var_res[6] # 75m is index 6
    for d, depth in enumerate(CANONICAL_DEPTHS):
        ratio = var_75m / max(1e-6, var_res[d])
        print(f"{depth:7.1f}m | {sigma_raw[d]:14.4f}°C | {sigma_res[d]:15.4f}°C | {var_res[d]:13.4f}°C² | {ratio:17.2f}x")
        
    # 5. Natural Oceanographic Inversion Frequency Audit
    print("\n[5] Auditing Natural Temperature Inversions in Ground Truth (GLORYS12V1 Training Data):")
    print("Checking where theta(d+1) > theta(d) across adjacent depth levels:")
    print(f"{'Depth Interval':<20} | {'Total Valid Pairs':>18} | {'Inversion Count':>16} | {'Inversion Rate (%)':>18}")
    print("-" * 80)
    
    inversion_stats = []
    for d in range(len(CANONICAL_DEPTHS) - 1):
        z_top = CANONICAL_DEPTHS[d]
        z_bot = CANONICAL_DEPTHS[d+1]
        pair_mask = M_train[:, d] & M_train[:, d+1]
        n_pairs = int(np.sum(pair_mask))
        if n_pairs > 0:
            diff_z = Y_train[pair_mask, d+1] - Y_train[pair_mask, d]
            inversions = int(np.sum(diff_z > 0.05)) # threshold of 0.05°C
            pct = inversions / n_pairs * 100.0
            inversion_stats.append({
                "interval": f"{float(z_top):.0f}m - {float(z_bot):.0f}m",
                "z_top": float(z_top),
                "z_bot": float(z_bot),
                "n_pairs": int(n_pairs),
                "inversions": int(inversions),
                "pct": float(pct)
            })
            print(f"{z_top:5.1f}m -> {z_bot:5.1f}m     | {n_pairs:18,d} | {inversions:16,d} | {pct:17.2f}%")
            
    # Save phase 1 findings
    phase1_summary = {
        "depths": [float(d) for d in CANONICAL_DEPTHS],
        "sigma_raw_train": [float(s) for s in sigma_raw],
        "sigma_residual_train": [float(s) for s in sigma_res],
        "var_residual_train": [float(v) for v in var_res],
        "inversion_stats": inversion_stats
    }
    out_path = os.path.join(repo_root, "results", "exploratory", "b10_phase1_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(phase1_summary, f, indent=2)
    print(f"\nSaved Phase 1 audit summary to {out_path}")
    return phase1_summary

if __name__ == "__main__":
    run_phase1_audit()
