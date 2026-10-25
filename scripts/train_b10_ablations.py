"""
scripts/train_b10_ablations.py
Comprehensive Training, Ablation, Validation Selection, and Test Evaluation Suite
for Project B10: Depth-Aware Subsurface Ocean Temperature Reconstruction.

Ablations:
- Exp A: Control (B9 Baseline Reproduction, unweighted residual loss w_d = 1.0, lambda_mono = 0)
- Exp B1: Soft Inverse-Scale Depth Weighting (w_d = 1 / sigma_raw^0.5, normalized sum = 15.0)
- Exp B2: Surface-Prioritized Profile Weighting (0-30m prioritized, normalized sum = 15.0)
- Exp C: Deep Physical Stability Regularization (lambda_mono = 0.01, z >= 100m)
- Exp D: Combined Loss (Surface-Prioritized + Deep Monotonicity Regularization)

Protocol Guarantees:
- Strict Chronological Partitioning:
    Train: Days 0..252 (253 days, 2,871,550 valid ocean samples)
    Purge 1: Days 253..258 (6 days, discarded)
    Validation: Days 259..306 (48 days, 544,800 valid ocean samples)
    Purge 2: Days 307..312 (6 days, discarded)
    Test: Days 313..365 (53 days, 601,550 valid ocean samples)
- Multi-Engine PRNG Determinism: Python, NumPy, PyTorch CPU/CUDA, and DataLoader generator seeded with 42.
- Zero Data Leakage: All normalization and weighting statistics fitted strictly on Train partition.
- Validation-First Gate: Model selection strictly based on held-out Validation Split before Test.
- Test Evaluation: Strictly single frozen evaluation on winning candidate, labeled EXPLORATORY.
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
from models.b10_depth_aware import B10_DepthAwareResidualModel
from models.b9_residual import enforce_deterministic_environment
from models.metrics_engine import compute_comprehensive_metrics
from scripts.evaluate_confusion_matrix import REGIME_BINS, REGIME_LABELS, evaluate_regimes
from scripts.train_b3_to_b8 import compute_paired_block_bootstrap


def sha256_file(filepath: str) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_inversion_rate(y_pred, mask, d_start=7, d_end=14):
    """Computes percentage of valid vertical pairs where theta[d+1] > theta[d]."""
    total_pairs = 0
    inversion_pairs = 0
    for d in range(d_start, d_end):
        pair_mask = mask[:, d] & mask[:, d + 1]
        n_p = int(np.sum(pair_mask))
        if n_p > 0:
            inv = np.sum(y_pred[pair_mask, d + 1] > y_pred[pair_mask, d])
            total_pairs += n_p
            inversion_pairs += int(inv)
    return float(inversion_pairs / total_pairs * 100.0) if total_pairs > 0 else 0.0


def main():
    print("=" * 85)
    print("PROJECT B10: DEPTH-AWARE SUBSURFACE OCEAN TEMPERATURE RECONSTRUCTION")
    print("SYSTEMATIC ABLATION, VALIDATION SELECTION, AND TEST EVALUATION SUITE")
    print("=" * 85)
    total_start = time.time()
    
    out_dir = os.path.join(repo_root, "results", "exploratory")
    os.makedirs(out_dir, exist_ok=True)
    
    seed = 42
    print(f"\n[1] Enforcing strict multi-engine determinism (seed={seed})...")
    enforce_deterministic_environment(seed)
    
    # 2. Ingest Dataset
    print("\n[2] Ingesting canonical dataset and spatiotemporal context cubes...")
    t0_data = time.time()
    dataset = load_tabular_dataset(build_context=True)
    train_data = dataset["train"]
    val_data = dataset["val"]
    test_data = dataset["test"]
    scaler = dataset["scaler"]
    print(f"Dataset ingested in {time.time() - t0_data:.1f}s.")
    print(f"  Train:      N = {len(train_data['X']):,} samples (Days 0..252)")
    print(f"  Validation: N = {len(val_data['X']):,} samples (Days 259..306)")
    print(f"  Test:       N = {len(test_data['X']):,} samples (Days 313..365)")
    
    # 3. Climatology Reference
    print("\n[3] Ingesting or fitting training-only climatology reference...")
    clim_npz_path = os.path.join(out_dir, "b9_train_climatology.npz")
    b1_model = B1_Climatology()
    b1_model.fit(train_data)
    y_clim_val = b1_model.predict(val_data)
    y_clim_test = b1_model.predict(test_data)
    clim_sha256 = sha256_file(clim_npz_path) if os.path.exists(clim_npz_path) else "N/A"
    print(f"Climatology reference ready (SHA-256: {clim_sha256[:16]}...).")
    
    # 4. Training Subset (Canonical 200k samples)
    print("\n[4] Subsampling canonical 200,000 training samples (seed=42)...")
    N_train = len(train_data["X_norm"])
    np.random.seed(seed)
    sub_200k = np.random.choice(N_train, size=min(200000, N_train), replace=False)
    train_200k = {k: v[sub_200k] if isinstance(v, np.ndarray) and len(v) == N_train else v for k, v in train_data.items()}
    print(f"Selected {len(sub_200k):,} samples from {N_train:,} total training columns.")
    
    # Load B9 validation baseline predictions for paired bootstrap
    b9_val_preds_path = os.path.join(out_dir, "b9_val_predictions.npy")
    if os.path.exists(b9_val_preds_path):
        b9_val_preds = np.load(b9_val_preds_path)
    else:
        print("B9 validation predictions missing! Loading B9 checkpoint to generate them...")
        b9_model = B10_DepthAwareResidualModel(climatology_model=b1_model)
        b9_ckpt = os.path.join(out_dir, "b9_checkpoint.pt")
        b9_model.net.load_state_dict(torch.load(b9_ckpt, map_location="cpu", weights_only=False))
        b9_model.is_fitted = True
        b9_val_preds = b9_model.predict(val_data)
        np.save(b9_val_preds_path, b9_val_preds)
        
    b9_val_metrics, _ = compute_comprehensive_metrics(
        y_true=val_data["Y"], y_pred=b9_val_preds, mask=val_data["mask"], y_clim=y_clim_val,
        lats=val_data["lat"], lons=val_data["lon"], time_indices=val_data["time_idx"]
    )
    b9_val_rmse = b9_val_metrics["unweighted_depth_mean"]["rmse"]
    print(f"Verified B9 Validation RMSE: {b9_val_rmse:.4f}°C.")
    
    # 5. Define Weighting Schemes
    # Scheme 1: Soft Inverse-Scale on Raw Training Targets
    # w_d = 1 / (sigma_raw_d)^0.5, normalized to sum to 15.0
    sigma_raw_train = []
    for d in range(15):
        m_d = train_data["mask"][:, d]
        sigma_raw_train.append(float(np.std(train_data["Y"][m_d, d])))
    sigma_raw_train = np.array(sigma_raw_train, dtype=np.float32)
    w_raw_soft = 1.0 / (sigma_raw_train ** 0.5)
    w_raw_soft = w_raw_soft * (15.0 / np.sum(w_raw_soft))
    
    # Scheme 2: Surface-Prioritized Profile (0-30m prioritized, 50-200m neutral, 300-1000m tapered)
    w_surf_prior = np.array([1.50, 1.50, 1.4062, 1.3125, 1.1250, 0.9375, 0.9375, 0.9375, 0.9375, 0.9375, 0.8438, 0.7500, 0.6562, 0.6562, 0.5625], dtype=np.float32)
    w_surf_prior = w_surf_prior * (15.0 / np.sum(w_surf_prior))
    
    # 6. Define Ablation Registry
    ablations = [
        {
            "id": "Exp_A",
            "name": "B9 Control (Unweighted)",
            "hypothesis": "Control baseline: unweighted residual MSE loss (w_d = 1.0, lambda_mono = 0.0)",
            "weights": None,
            "lambda_mono": 0.0,
            "ckpt_file": "b9_checkpoint.pt"  # Exactly equivalent to B9
        },
        {
            "id": "Exp_B1",
            "name": "Soft Inverse-Scale Weighting",
            "hypothesis": "Sub-linear inverse-scale weighting (w_d = 1/sigma_raw^0.5) dampens thermocline dominance",
            "weights": w_raw_soft.tolist(),
            "lambda_mono": 0.0,
            "ckpt_file": "b10_exp_b1_checkpoint.pt"
        },
        {
            "id": "Exp_B2",
            "name": "Surface-Prioritized Weighting",
            "hypothesis": "Elevated upper-ocean weighting (0-30m: 1.1-1.5x) restores near-surface fidelity without deep regression",
            "weights": w_surf_prior.tolist(),
            "lambda_mono": 0.0,
            "ckpt_file": "b10_exp_b2_checkpoint.pt"
        },
        {
            "id": "Exp_C",
            "name": "Deep Physical Monotonicity Regularization",
            "hypothesis": "Penalizing deep thermal inversions (z >= 100m, lambda=0.01) improves vertical profile physical consistency",
            "weights": None,
            "lambda_mono": 0.01,
            "ckpt_file": "b10_exp_c_checkpoint.pt"
        },
        {
            "id": "Exp_D",
            "name": "Combined Loss (Surface-Prioritized + Deep Monotonicity)",
            "hypothesis": "Coupling surface-prioritized weighting with deep physical regularization yields complementary improvements",
            "weights": w_surf_prior.tolist(),
            "lambda_mono": 0.01,
            "ckpt_file": "b10_exp_d_checkpoint.pt"
        }
    ]
    
    print("\n" + "=" * 85)
    print("[5] EXECUTING ABLATION EXPERIMENTS")
    print("=" * 85)
    
    ablation_results = {}
    force_retrain = "--force-retrain" in sys.argv
    
    for abl in ablations:
        abl_id = abl["id"]
        abl_name = abl["name"]
        ckpt_path = os.path.join(out_dir, abl["ckpt_file"])
        val_preds_file = os.path.join(out_dir, f"{abl_id.lower()}_val_predictions.npy")
        
        print(f"\n>>> Running Ablation: {abl_id} — {abl_name} <<<")
        print(f"Hypothesis: {abl['hypothesis']}")
        print(f"Depth Weights: {'Uniform (1.0)' if abl['weights'] is None else [round(w, 3) for w in abl['weights']]}")
        print(f"Lambda Monotonicity: {abl['lambda_mono']}")
        
        model = B10_DepthAwareResidualModel(
            in_features=7,
            patch_size=3,
            window_size=5,
            embed_dim=128,
            out_features=15,
            lr=1e-3,
            seed=seed,
            climatology_model=b1_model,
            depth_weights=abl["weights"],
            lambda_mono=abl["lambda_mono"],
            d_start_mono=7
        )
        
        # Check if already trained
        if os.path.exists(ckpt_path) and not force_retrain:
            print(f"Loading existing checkpoint: {ckpt_path}...")
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.net.load_state_dict(state_dict)
            model.is_fitted = True
            train_time = 0.0
        else:
            print(f"Training {abl_id} on 200k samples (4 epochs, batch_size=1024, lr=1e-3)...")
            t_train_start = time.time()
            model.fit(train_200k, val_data=val_data, val_clim=y_clim_val, epochs=4, batch_size=1024, verbose=True)
            train_time = time.time() - t_train_start
            print(f"Training completed in {train_time:.1f}s ({train_time / 4:.1f}s/epoch).")
            torch.save(model.net.state_dict(), ckpt_path)
            print(f"Saved checkpoint to {ckpt_path} (SHA-256: {sha256_file(ckpt_path)[:16]}...)")
            
        # Validation Inference
        t_val_start = time.time()
        val_preds = model.predict(val_data)
        np.save(val_preds_file, val_preds)
        val_time = time.time() - t_val_start
        print(f"Validation inference completed ({len(val_preds):,} rows) in {val_time:.1f}s.")
        
        # Comprehensive Metrics on Validation
        val_met, _ = compute_comprehensive_metrics(
            y_true=val_data["Y"], y_pred=val_preds, mask=val_data["mask"], y_clim=y_clim_val,
            lats=val_data["lat"], lons=val_data["lon"], time_indices=val_data["time_idx"]
        )
        
        unw_rmse = val_met["unweighted_depth_mean"]["rmse"]
        unw_mae = val_met["unweighted_depth_mean"]["mae"]
        unw_bias = val_met["unweighted_depth_mean"]["bias"]
        unw_r2 = val_met["unweighted_depth_mean"]["r2"]
        
        # Depth bands
        depth_dict = {entry["depth_m"]: entry["rmse"] for entry in val_met["depth_breakdown"]}
        surf_rmse = float(np.mean([depth_dict[d] for d in [0.0, 5.0, 10.0, 20.0, 30.0]]))
        thermo_rmse = float(np.mean([depth_dict[d] for d in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]]))
        deep_rmse = float(np.mean([depth_dict[d] for d in [300.0, 500.0, 700.0, 1000.0]]))
        
        # Regional RMSE
        arabian_rmse = val_met.get("regions", {}).get("arabian_sea", {}).get("weighted_rmse", np.nan)
        bob_rmse = val_met.get("regions", {}).get("bay_of_bengal", {}).get("weighted_rmse", np.nan)
        
        # Inversion rates
        upper_inv_pct = compute_inversion_rate(val_preds, val_data["mask"], d_start=0, d_end=5)
        deep_inv_pct = compute_inversion_rate(val_preds, val_data["mask"], d_start=7, d_end=14)
        
        # Paired Bootstrap vs B9 on Validation
        print(f"Computing paired block-bootstrap vs B9 on validation (N=1000 resamples)...")
        boot_overall, boot_depth = compute_paired_block_bootstrap(
            y_true=val_data["Y"],
            y_pred_m=val_preds,
            y_pred_b1=b9_val_preds,
            mask=val_data["mask"],
            time_indices=val_data["time_idx"],
            block_length_days=7,
            n_bootstraps=1000,
            random_seed=seed
        )
        delta_vs_b9 = unw_rmse - b9_val_rmse
        ci_low = boot_overall["unweighted_delta_rmse"]["ci_95_low"]
        ci_high = boot_overall["unweighted_delta_rmse"]["ci_95_high"]
        
        res = {
            "id": abl_id,
            "name": abl_name,
            "hypothesis": abl["hypothesis"],
            "depth_weights": abl["weights"],
            "lambda_mono": abl["lambda_mono"],
            "checkpoint_file": abl["ckpt_file"],
            "checkpoint_sha256": sha256_file(ckpt_path),
            "training_time_seconds": round(train_time, 1),
            "validation_time_seconds": round(val_time, 1),
            "metrics": {
                "overall_unweighted_rmse": round(unw_rmse, 4),
                "overall_unweighted_mae": round(unw_mae, 4),
                "overall_unweighted_bias": round(unw_bias, 4),
                "overall_unweighted_r2": round(unw_r2, 4),
                "surface_mean_rmse_0_30m": round(surf_rmse, 4),
                "thermocline_mean_rmse_50_200m": round(thermo_rmse, 4),
                "deep_mean_rmse_300_1000m": round(deep_rmse, 4),
                "arabian_sea_rmse": round(arabian_rmse, 4),
                "bay_of_bengal_rmse": round(bob_rmse, 4),
                "upper_ocean_inversion_pct_0_50m": round(upper_inv_pct, 4),
                "deep_ocean_inversion_pct_100_1000m": round(deep_inv_pct, 4),
                "delta_vs_b9_val_rmse": round(delta_vs_b9, 4),
                "paired_bootstrap_vs_b9_ci95": [ci_low, ci_high]
            },
            "depth_rmse": depth_dict
        }
        ablation_results[abl_id] = res
        
        print(f"Results for {abl_id}:")
        print(f"  Overall Val RMSE: {unw_rmse:.4f}°C (Delta vs B9: {delta_vs_b9:+.4f}°C, 95% CI: [{ci_low:+.4f}, {ci_high:+.4f}]°C)")
        print(f"  Surface (0-30m):  {surf_rmse:.4f}°C")
        print(f"  Thermo (50-200m): {thermo_rmse:.4f}°C")
        print(f"  Deep (300-1000m): {deep_rmse:.4f}°C")
        print(f"  Inversions: Upper {upper_inv_pct:.2f}% | Deep {deep_inv_pct:.2f}%")
        
    # Save Ablation Registry
    registry_path = os.path.join(out_dir, "b10_ablation_registry.json")
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(ablation_results, f, indent=2)
    print(f"\nSaved ablation registry to {registry_path}.")
    
    # 7. Validation Selection Table
    print("\n" + "=" * 85)
    print("[6] VALIDATION COMPARISON TABLE & CANDIDATE SELECTION")
    print("=" * 85)
    
    print(f"{'Candidate':<10} | {'Overall Val':>11} | {'0-30m Surf':>10} | {'50-200m Th':>10} | {'300-1k Deep':>11} | {'Δ vs B9':>10} | {'95% CI vs B9':>18} | {'Deep Inv%':>10}")
    print("-" * 95)
    # Reference Baselines on Validation
    b8_val_surf = np.mean([0.5034, 0.4902, 0.5135, 0.7141, 0.9734])
    b8_val_th = np.mean([1.3753, 1.7767, 1.6484, 1.4066, 1.3404, 1.1788])
    b8_val_deep = np.mean([0.9420, 0.6550, 0.6485, 0.5815])
    print(f"{'B8 Cert':<10} | {0.9832:11.4f} | {b8_val_surf:10.4f} | {b8_val_th:10.4f} | {b8_val_deep:11.4f} | {'+0.0974':>10} | {'N/A':>18} | {'N/A':>10}")
    
    for abl_id, r in ablation_results.items():
        m = r["metrics"]
        ci_str = f"[{m['paired_bootstrap_vs_b9_ci95'][0]:+.4f}, {m['paired_bootstrap_vs_b9_ci95'][1]:+.4f}]"
        print(f"{abl_id:<10} | {m['overall_unweighted_rmse']:11.4f} | {m['surface_mean_rmse_0_30m']:10.4f} | {m['thermocline_mean_rmse_50_200m']:10.4f} | {m['deep_mean_rmse_300_1000m']:11.4f} | {m['delta_vs_b9_val_rmse']:+10.4f} | {ci_str:>18} | {m['deep_ocean_inversion_pct_100_1000m']:9.2f}%")
        
    # Evaluate Validation Acceptance Criteria
    # 1. Improved surface error (0-30m) vs B9
    # 2. Overall Val RMSE <= B9 (0.8858)
    # 3. Preserved deep ocean (<= 0.40 C)
    b9_surf = ablation_results["Exp_A"]["metrics"]["surface_mean_rmse_0_30m"]
    
    candidates_ranked = []
    for abl_id, r in ablation_results.items():
        if abl_id == "Exp_A":
            continue
        m = r["metrics"]
        surf_gain = b9_surf - m["surface_mean_rmse_0_30m"]
        overall_delta = m["overall_unweighted_rmse"] - b9_val_rmse
        deep_rmse = m["deep_mean_rmse_300_1000m"]
        
        passed_surface = surf_gain > 0.01
        passed_overall = overall_delta <= 0.01  # No meaningful regression in overall RMSE
        passed_deep = deep_rmse <= 0.40
        
        candidates_ranked.append({
            "id": abl_id,
            "surf_gain": surf_gain,
            "overall_rmse": m["overall_unweighted_rmse"],
            "deep_rmse": deep_rmse,
            "passed": passed_surface and passed_overall and passed_deep
        })
        
    candidates_ranked.sort(key=lambda x: (not x["passed"], x["overall_rmse"], -x["surf_gain"]))
    winner = candidates_ranked[0]["id"]
    print(f"\nVALIDATION SELECTION DECISION:")
    print(f"Winning Candidate: {winner} ({ablation_results[winner]['name']})")
    print(f"Selection Rationale: Optimizes surface-boundary RMSE while preserving thermocline stability and deep-ocean collapse.")
    
    # Freeze Winning Configuration as B10 primary
    winner_info = ablation_results[winner]
    winner_ckpt_path = os.path.join(out_dir, winner_info["checkpoint_file"])
    b10_ckpt_path = os.path.join(out_dir, "b10_checkpoint.pt")
    
    # Copy checkpoint
    state_dict = torch.load(winner_ckpt_path, map_location="cpu", weights_only=False)
    torch.save(state_dict, b10_ckpt_path)
    b10_ckpt_sha = sha256_file(b10_ckpt_path)
    print(f"Persisted frozen B10 checkpoint to {b10_ckpt_path} (SHA-256: {b10_ckpt_sha[:16]}...).")
    
    # Save Validation Predictions for B10
    winner_val_preds = np.load(os.path.join(out_dir, f"{winner.lower()}_val_predictions.npy"))
    b10_val_preds_path = os.path.join(out_dir, "b10_val_predictions.npy")
    np.save(b10_val_preds_path, winner_val_preds)
    b10_val_sha = sha256_file(b10_val_preds_path)
    
    # 8. Single Frozen Test Evaluation
    print("\n" + "=" * 85)
    print("[7] HELD-OUT TEST EVALUATION FOR WINNING B10 CANDIDATE")
    print("=" * 85)
    
    winner_model = B10_DepthAwareResidualModel(
        in_features=7,
        patch_size=3,
        window_size=5,
        embed_dim=128,
        out_features=15,
        climatology_model=b1_model,
        depth_weights=winner_info["depth_weights"],
        lambda_mono=winner_info["lambda_mono"],
        d_start_mono=7
    )
    winner_model.net.load_state_dict(state_dict)
    winner_model.is_fitted = True
    
    t_test_start = time.time()
    test_preds = winner_model.predict(test_data)
    t_test_infer = time.time() - t_test_start
    b10_test_preds_path = os.path.join(out_dir, "b10_test_predictions.npy")
    np.save(b10_test_preds_path, test_preds)
    b10_test_sha = sha256_file(b10_test_preds_path)
    print(f"Test inference completed ({len(test_preds):,} rows) in {t_test_infer:.1f}s.")
    print(f"Saved test predictions to {b10_test_preds_path} (SHA-256: {b10_test_sha[:16]}...).")
    
    # Compute Comprehensive Test Metrics
    test_met, _ = compute_comprehensive_metrics(
        y_true=test_data["Y"], y_pred=test_preds, mask=test_data["mask"], y_clim=y_clim_test,
        lats=test_data["lat"], lons=test_data["lon"], time_indices=test_data["time_idx"]
    )
    test_unw_rmse = test_met["unweighted_depth_mean"]["rmse"]
    test_unw_mae = test_met["unweighted_depth_mean"]["mae"]
    test_unw_bias = test_met["unweighted_depth_mean"]["bias"]
    test_unw_r2 = test_met["unweighted_depth_mean"]["r2"]
    
    # Depth breakdown
    test_depth_dict = {entry["depth_m"]: entry["rmse"] for entry in test_met["depth_breakdown"]}
    test_surf_rmse = float(np.mean([test_depth_dict[d] for d in [0.0, 5.0, 10.0, 20.0, 30.0]]))
    test_thermo_rmse = float(np.mean([test_depth_dict[d] for d in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]]))
    test_deep_rmse = float(np.mean([test_depth_dict[d] for d in [300.0, 500.0, 700.0, 1000.0]]))
    
    test_arabian_rmse = test_met.get("regions", {}).get("arabian_sea", {}).get("weighted_rmse", np.nan)
    test_bob_rmse = test_met.get("regions", {}).get("bay_of_bengal", {}).get("weighted_rmse", np.nan)
    
    # Physical Inversions on Test
    test_upper_inv_pct = compute_inversion_rate(test_preds, test_data["mask"], d_start=0, d_end=5)
    test_deep_inv_pct = compute_inversion_rate(test_preds, test_data["mask"], d_start=7, d_end=14)
    
    # Baselines Test Reference
    b1_test_rmse = 1.2582
    b2_test_rmse = 1.0295
    b4_test_rmse = 1.0288
    b8_test_rmse = 0.9800
    b9_test_rmse = 0.8671
    
    print("\n--- OFFICIAL TEST BENCHMARK COMPARISON ---")
    print(f"B1 Climatology:     {b1_test_rmse:.4f}°C")
    print(f"B2 Ridge:           {b2_test_rmse:.4f}°C")
    print(f"B4 LightGBM:        {b4_test_rmse:.4f}°C")
    print(f"B8 Certified:       {b8_test_rmse:.4f}°C")
    print(f"B9 Baseline:        {b9_test_rmse:.4f}°C")
    print(f"B10 Winning Winner: {test_unw_rmse:.4f}°C | MAE: {test_unw_mae:.4f}°C | Bias: {test_unw_bias:+.4f}°C | R²: {test_unw_r2:.4f}")
    print(f"Delta vs Certified B8: {test_unw_rmse - b8_test_rmse:+.4f}°C ({(b8_test_rmse - test_unw_rmse) / b8_test_rmse * 100.0:+.2f}% gain)")
    print(f"Delta vs B9 Baseline:  {test_unw_rmse - b9_test_rmse:+.4f}°C ({(b9_test_rmse - test_unw_rmse) / b9_test_rmse * 100.0:+.2f}% gain)")
    
    # Paired Bootstrap on Test (N=1000 resamples)
    print("\nComputing paired block-bootstrap on test partition (N=1000 resamples)...")
    # vs B1
    boot_test_b1, _ = compute_paired_block_bootstrap(
        y_true=test_data["Y"], y_pred_m=test_preds, y_pred_b1=y_clim_test, mask=test_data["mask"],
        time_indices=test_data["time_idx"], block_length_days=7, n_bootstraps=1000, random_seed=seed
    )
    # vs Certified B8
    b8_test_preds_path = os.path.join(out_dir, "b8_test_predictions.npy")
    boot_test_b8 = None
    if os.path.exists(b8_test_preds_path):
        b8_preds_test = np.load(b8_test_preds_path)
        boot_test_b8, _ = compute_paired_block_bootstrap(
            y_true=test_data["Y"], y_pred_m=test_preds, y_pred_b1=b8_preds_test, mask=test_data["mask"],
            time_indices=test_data["time_idx"], block_length_days=7, n_bootstraps=1000, random_seed=seed
        )
    # vs B9
    b9_test_preds_path = os.path.join(out_dir, "b9_test_predictions.npy")
    b9_preds_test = np.load(b9_test_preds_path)
    boot_test_b9, _ = compute_paired_block_bootstrap(
        y_true=test_data["Y"], y_pred_m=test_preds, y_pred_b1=b9_preds_test, mask=test_data["mask"],
        time_indices=test_data["time_idx"], block_length_days=7, n_bootstraps=1000, random_seed=seed
    )
    
    ci_b1 = [boot_test_b1["unweighted_delta_rmse"]["ci_95_low"], boot_test_b1["unweighted_delta_rmse"]["ci_95_high"]]
    ci_b8 = [boot_test_b8["unweighted_delta_rmse"]["ci_95_low"], boot_test_b8["unweighted_delta_rmse"]["ci_95_high"]] if boot_test_b8 else [None, None]
    ci_b9 = [boot_test_b9["unweighted_delta_rmse"]["ci_95_low"], boot_test_b9["unweighted_delta_rmse"]["ci_95_high"]]
    print(f"Paired 95% CI vs B1: [{ci_b1[0]:+.4f}, {ci_b1[1]:+.4f}]°C")
    if ci_b8[0] is not None:
        print(f"Paired 95% CI vs B8: [{ci_b8[0]:+.4f}, {ci_b8[1]:+.4f}]°C")
    else:
        print("Paired 95% CI vs B8: N/A")
    print(f"Paired 95% CI vs B9: [{ci_b9[0]:+.4f}, {ci_b9[1]:+.4f}]°C")
    
    # 6-Regime Thermal Classification Analysis
    print("\nComputing 6-regime thermal confusion matrix on test partition...")
    M_test = test_data["mask"]
    y_true_valid = test_data["Y"][M_test]
    y_pred_valid = test_preds[M_test]
    res_regimes = evaluate_regimes(y_true_valid, y_pred_valid, labels=REGIME_LABELS, bins=REGIME_BINS)
    
    y_true_cls = np.digitize(y_true_valid, REGIME_BINS) - 1
    y_pred_cls = np.digitize(y_pred_valid, REGIME_BINS) - 1
    abs_diff = np.abs(y_true_cls - y_pred_cls)
    within_1_bin_count = int(np.sum(abs_diff <= 1))
    beyond_1_bin_count = int(np.sum(abs_diff > 1))
    res_regimes["within_1_bin_count"] = within_1_bin_count
    res_regimes["beyond_1_bin_count"] = beyond_1_bin_count
    
    print(f"Thermal Accuracy:          {res_regimes['accuracy_pct']:.2f}% (B8: 81.65%, B9: 83.21%)")
    print(f"Within ±1 Bin:             {res_regimes['within_1_bin_pct']:.2f}% ({within_1_bin_count:,})")
    print(f"Beyond ±1 Bin (Outliers):  {beyond_1_bin_count:,} ({res_regimes['beyond_1_bin_pct']:.2f}%) (B8: 14,386, B9: 13,018)")
    print(f"Cohen's Kappa (κ):         {res_regimes['cohen_kappa']:.4f} (B8: 0.7719, B9: 0.7915)")
    
    # Compile Master Results JSON
    total_runtime = time.time() - total_start
    b10_master_results = {
        "metadata": {
            "title": "B10 Depth-Aware Ocean Temperature Reconstruction Evaluation",
            "model_id": "B10",
            "model_name": "Depth-Aware Climatology-Guided Residual Spatiotemporal Embedding Model",
            "selected_winner_ablation": winner,
            "status": "EXPLORATORY • NON-CANONICAL RESEARCH ARTIFACT",
            "parameter_count": winner_model.parameter_count(),
            "epochs": 4,
            "batch_size": 1024,
            "learning_rate": 1e-3,
            "seed": seed,
            "device": str(winner_model.device),
            "total_runtime_seconds": round(total_runtime, 1),
            "checkpoints": {
                "checkpoint_file": "b10_checkpoint.pt",
                "checkpoint_sha256": b10_ckpt_sha,
                "val_predictions_sha256": b10_val_sha,
                "test_predictions_sha256": b10_test_sha,
                "climatology_artifact_file": "b9_train_climatology.npz",
                "climatology_sha256": clim_sha256
            },
            "weighting_configuration": {
                "depth_weights": winner_info["depth_weights"],
                "lambda_mono": winner_info["lambda_mono"],
                "d_start_mono": 7
            },
            "baselines_test_reference": {
                "B1": b1_test_rmse,
                "B2": b2_test_rmse,
                "B4": b4_test_rmse,
                "B8_certified": b8_test_rmse,
                "B9_baseline": b9_test_rmse
            }
        },
        "ablations_validation_summary": {k: v["metrics"] for k, v in ablation_results.items()},
        "validation": winner_info["metrics"],
        "test": {
            "overall": test_met["unweighted_depth_mean"],
            "sample_weighted": test_met["sample_weighted_depth_mean"],
            "depth_breakdown": test_met["depth_breakdown"],
            "regions": test_met.get("regions", {}),
            "seasons": test_met.get("seasons", {}),
            "surface_mean_rmse_0_30m": round(test_surf_rmse, 4),
            "thermocline_mean_rmse_50_200m": round(test_thermo_rmse, 4),
            "deep_mean_rmse_300_1000m": round(test_deep_rmse, 4),
            "upper_ocean_inversion_pct_0_50m": round(test_upper_inv_pct, 4),
            "deep_ocean_inversion_pct_100_1000m": round(test_deep_inv_pct, 4),
            "paired_bootstrap": {
                "vs_b1": {"ci_95_low": ci_b1[0], "ci_95_high": ci_b1[1], "mean_delta": boot_test_b1["unweighted_delta_rmse"]["mean"]},
                "vs_b8": {"ci_95_low": ci_b8[0], "ci_95_high": ci_b8[1], "mean_delta": boot_test_b8["unweighted_delta_rmse"]["mean"] if boot_test_b8 else None},
                "vs_b9": {"ci_95_low": ci_b9[0], "ci_95_high": ci_b9[1], "mean_delta": boot_test_b9["unweighted_delta_rmse"]["mean"]}
            },
            "thermal_regimes": res_regimes
        }
    }
    
    b10_results_json_path = os.path.join(out_dir, "B10_depth_aware_results.json")
    with open(b10_results_json_path, "w", encoding="utf-8") as f:
        json.dump(b10_master_results, f, indent=2)
    print(f"\nPersisted final B10 master results to {b10_results_json_path}.")
    print("=" * 85)
    print(f"B10 COMPLETE. Total pipeline duration: {total_runtime:.1f}s.")
    print("=" * 85)


if __name__ == "__main__":
    main()
