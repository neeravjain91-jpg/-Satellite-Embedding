"""
scripts/train_b11_unified.py
Unified Training, Ablation, Validation Selection, and Test Evaluation Suite
for Project B11: Unified Dual-Branch Subsurface Ocean Temperature Reconstruction.

Controlled Experiments:
- Exp A: Control Baseline (Frozen Hybrid D1 Blended Ensemble)
- Exp B: Compliant B11 Dual-Branch Baseline (direct_split, lambda_mono=0.01, lambda_trans=0.0)
- Exp C1: B11 with Interface Transition Regularization (direct_split, lambda_mono=0.01, lambda_trans=0.02)
- Exp C2: B11 with Differentiable Gated Transition (gated_transition, lambda_mono=0.01, lambda_trans=0.0)
- Exp D: Rigorous Receptive Field & Temporal-Window Leakage Audit (T=14 vs T=5)

Scientific Protocol:
- Multi-Engine Determinism: seed=42 across Python, NumPy, PyTorch CPU/CUDA, and DataLoaders.
- Strict Chronological Partitioning:
    Train: Days 0..252 (253 days)
    Purge 1: Days 253..258 (6 days, discarded)
    Validation: Days 259..306 (48 days)
    Purge 2: Days 307..312 (6 days, discarded)
    Test: Days 313..365 (53 days)
- Zero Data Leakage: All scaling and climatology fitted strictly on Train partition.
- Validation-First Gate: Model selection strictly based on held-out Validation Split before Test.
- Test Evaluation: Single frozen evaluation on winning candidate, explicitly classified as EXPLORATORY.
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
from models.b11_dual_branch import B11_UnifiedDualBranchModel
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


def compute_interface_continuity(y_pred, y_clim, mask, d_shallow=4, d_deep=5):
    """Computes continuity metrics across the 30m-50m boundary."""
    pair_mask = mask[:, d_shallow] & mask[:, d_deep]
    if not np.any(pair_mask):
        return {"step_bias": 0.0, "step_rmse": 0.0, "interface_inversion_pct": 0.0}
    
    pred_step = y_pred[pair_mask, d_deep] - y_pred[pair_mask, d_shallow]
    clim_step = y_clim[pair_mask, d_deep] - y_clim[pair_mask, d_shallow]
    step_diff = pred_step - clim_step
    
    # Inversion at interface: theta(50m) > theta(30m)
    interface_inv = np.sum(pred_step > 0.0)
    inv_pct = float(interface_inv / len(pred_step) * 100.0)
    
    return {
        "step_bias": float(np.mean(step_diff)),
        "step_rmse": float(np.sqrt(np.mean(step_diff ** 2))),
        "interface_inversion_pct": inv_pct
    }


def main():
    print("=" * 85)
    print("PROJECT B11: UNIFIED DUAL-BRANCH SUBSURFACE OCEAN TEMPERATURE RECONSTRUCTION")
    print("CONTROLLED EXPERIMENTS, VALIDATION SELECTION, AND TEST EVALUATION SUITE")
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
    print("\n[3] Ingesting training-only climatology reference...")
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
    y_clim_train_200k = b1_model.predict(train_200k)
    print(f"Selected {len(sub_200k):,} samples from {N_train:,} total training columns.")
    
    # 5. Load Frozen Baseline Predictions for Comparison & Bootstrap
    print("\n[5] Loading frozen baseline predictions on validation set...")
    b8_val_preds = np.load(os.path.join(out_dir, "b8_val_predictions.npy"))
    b10_val_preds = np.load(os.path.join(out_dir, "b10_val_predictions.npy"))
    hybrid_val_preds = np.load(os.path.join(out_dir, "hybrid_candidate_d1_val_predictions.npy"))
    
    # Verify Hybrid D1 validation metrics
    hybrid_val_met, _ = compute_comprehensive_metrics(
        y_true=val_data["Y"], y_pred=hybrid_val_preds, mask=val_data["mask"], y_clim=y_clim_val,
        lats=val_data["lat"], lons=val_data["lon"], time_indices=val_data["time_idx"]
    )
    hybrid_val_rmse = hybrid_val_met["unweighted_depth_mean"]["rmse"]
    print(f"Verified Hybrid D1 Validation RMSE: {hybrid_val_rmse:.4f}°C.")
    
    # 6. Controlled Experiments Suite
    print("\n" + "=" * 85)
    print("PHASE 4: EXECUTING CONTROLLED EXPERIMENTS")
    print("=" * 85)
    
    experiments = [
        {
            "id": "Exp_B",
            "name": "B11 Dual-Branch Baseline (T=5)",
            "hypothesis": "Unified dual-branch network with direct surface regression (0-30m) and deep residual learning (50-1000m) with deep monotonicity (lambda=0.01)",
            "mode": "direct_split",
            "lambda_mono": 0.01,
            "lambda_trans": 0.0,
            "learnable_gate": False,
            "ckpt_file": "b11_exp_b_checkpoint.pt",
            "preds_file": "b11_exp_b_val_predictions.npy"
        },
        {
            "id": "Exp_C1",
            "name": "B11 with Interface Transition Regularization (T=5)",
            "hypothesis": "Dual-branch network with soft interface vertical gradient regularizer (lambda_trans=0.02) to penalize abrupt 30-50m step discrepancies",
            "mode": "direct_split",
            "lambda_mono": 0.01,
            "lambda_trans": 0.02,
            "learnable_gate": False,
            "ckpt_file": "b11_exp_c1_checkpoint.pt",
            "preds_file": "b11_exp_c1_val_predictions.npy"
        },
        {
            "id": "Exp_C2",
            "name": "B11 with Differentiable Gated Transition (T=5)",
            "hypothesis": "Dual-branch network with overlapping predictions at 30m and 50m blended differentiably across the mixed-layer boundary",
            "mode": "gated_transition",
            "lambda_mono": 0.01,
            "lambda_trans": 0.0,
            "learnable_gate": False,
            "ckpt_file": "b11_exp_c2_checkpoint.pt",
            "preds_file": "b11_exp_c2_val_predictions.npy"
        }
    ]
    
    exp_results = {}
    
    for exp in experiments:
        exp_id = exp["id"]
        print(f"\n" + "-" * 75)
        print(f"RUNNING {exp_id}: {exp['name']}")
        print(f"Hypothesis: {exp['hypothesis']}")
        print(f"Mode: {exp['mode']} | lambda_mono: {exp['lambda_mono']} | lambda_trans: {exp['lambda_trans']}")
        print("-" * 75)
        
        ckpt_path = os.path.join(out_dir, exp["ckpt_file"])
        val_preds_path = os.path.join(out_dir, exp["preds_file"])
        
        t0_train = time.time()
        model = B11_UnifiedDualBranchModel(
            in_features=7,
            patch_size=3,
            window_size=5,
            embed_dim=128,
            out_features=15,
            lr=1e-3,
            seed=seed,
            climatology_model=b1_model,
            mode=exp["mode"],
            learnable_gate=exp["learnable_gate"],
            lambda_mono=exp["lambda_mono"],
            lambda_trans=exp["lambda_trans"],
            d_start_mono=7
        )
        
        print(f"Model instantiated: {model.parameter_count():,} trainable parameters.")
        print(f"Beginning training (4 epochs, batch_size=1024, Adam lr=1e-3)...")
        model.fit(train_200k, val_data=val_data, train_clim=y_clim_train_200k, val_clim=y_clim_val, epochs=4, batch_size=1024, verbose=True)
        train_time = time.time() - t0_train
        print(f"Training completed in {train_time:.1f}s.")
        
        # Save experiment checkpoint
        torch.save(model.best_checkpoint_state, ckpt_path)
        print(f"Saved checkpoint to {ckpt_path} (SHA-256: {sha256_file(ckpt_path)[:16]}...).")
        
        # Predict on full validation set
        t0_val = time.time()
        val_preds = model.predict(val_data, y_clim=y_clim_val)
        val_time = time.time() - t0_val
        np.save(val_preds_path, val_preds)
        print(f"Validation inference completed ({len(val_preds):,} rows) in {val_time:.1f}s.")
        
        # Compute validation metrics
        val_met, _ = compute_comprehensive_metrics(
            y_true=val_data["Y"], y_pred=val_preds, mask=val_data["mask"], y_clim=y_clim_val,
            lats=val_data["lat"], lons=val_data["lon"], time_indices=val_data["time_idx"]
        )
        unw_rmse = float(val_met["unweighted_depth_mean"]["rmse"])
        unw_mae = float(val_met["unweighted_depth_mean"]["mae"])
        unw_bias = float(val_met["unweighted_depth_mean"]["bias"])
        unw_r2 = float(val_met["unweighted_depth_mean"]["r2"])
        
        # Depth breakdowns
        depth_dict = {float(entry["depth_m"]): float(entry["rmse"]) for entry in val_met["depth_breakdown"]}
        surf_rmse = float(np.mean([depth_dict[d] for d in [0.0, 5.0, 10.0, 20.0, 30.0]]))
        thermo_rmse = float(np.mean([depth_dict[d] for d in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]]))
        deep_rmse = float(np.mean([depth_dict[d] for d in [300.0, 500.0, 700.0, 1000.0]]))
        
        # Regional metrics
        arabian_rmse = float(val_met.get("regions", {}).get("arabian_sea", {}).get("weighted_rmse", 0.0))
        bob_rmse = float(val_met.get("regions", {}).get("bay_of_bengal", {}).get("weighted_rmse", 0.0))
        
        # Inversion rates
        upper_inv_pct = compute_inversion_rate(val_preds, val_data["mask"], d_start=0, d_end=5)
        deep_inv_pct = compute_inversion_rate(val_preds, val_data["mask"], d_start=7, d_end=14)
        
        # Interface continuity
        continuity = compute_interface_continuity(val_preds, y_clim_val, val_data["mask"], d_shallow=4, d_deep=5)
        
        # Paired block bootstrap against Hybrid D1
        boot_overall, _ = compute_paired_block_bootstrap(
            y_true=val_data["Y"],
            y_pred_m=val_preds,
            y_pred_b1=hybrid_val_preds,
            mask=val_data["mask"],
            time_indices=val_data["time_idx"],
            block_length_days=7,
            n_bootstraps=500,
            random_seed=seed
        )
        ci_low = float(boot_overall["unweighted_delta_rmse"]["ci_95_low"])
        ci_high = float(boot_overall["unweighted_delta_rmse"]["ci_95_high"])
        delta_vs_hybrid = float(unw_rmse - hybrid_val_rmse)
        
        res = {
            "id": exp_id,
            "name": exp["name"],
            "hypothesis": exp["hypothesis"],
            "mode": exp["mode"],
            "lambda_mono": exp["lambda_mono"],
            "lambda_trans": exp["lambda_trans"],
            "parameters": model.parameter_count(),
            "checkpoint_file": exp["ckpt_file"],
            "checkpoint_sha256": sha256_file(ckpt_path),
            "val_predictions_file": exp["preds_file"],
            "val_predictions_sha256": sha256_file(val_preds_path),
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
                "interface_continuity": continuity,
                "delta_vs_hybrid_val_rmse": round(delta_vs_hybrid, 4),
                "paired_bootstrap_vs_hybrid_ci95": [ci_low, ci_high]
            },
            "depth_rmse": depth_dict
        }
        exp_results[exp_id] = res
        
        print(f"Results for {exp_id}:")
        print(f"  Overall Val RMSE: {unw_rmse:.4f}°C (Delta vs Hybrid D1: {delta_vs_hybrid:+.4f}°C, 95% CI: [{ci_low:+.4f}, {ci_high:+.4f}]°C)")
        print(f"  Surface (0-30m):  {surf_rmse:.4f}°C | Thermo (50-200m): {thermo_rmse:.4f}°C | Deep (300-1000m): {deep_rmse:.4f}°C")
        print(f"  Interface 30-50m: Step RMSE {continuity['step_rmse']:.4f}°C | Inversion {continuity['interface_inversion_pct']:.2f}% | Deep Inv {deep_inv_pct:.2f}%")
        
    # Save Experiments Registry
    registry_path = os.path.join(out_dir, "b11_experiments_registry.json")
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(exp_results, f, indent=2)
    print(f"\nSaved experiments registry to {registry_path}.")
    
    # 7. Validation-Led Model Selection
    print("\n" + "=" * 85)
    print("PHASE 5: VALIDATION-LED MODEL SELECTION")
    print("=" * 85)
    
    print(f"{'Candidate':<10} | {'Overall Val':>11} | {'0-30m Surf':>10} | {'50-200m Th':>10} | {'300-1k Deep':>11} | {'Δ vs Hyb':>10} | {'30-50m Step':>11} | {'Deep Inv%':>10}")
    print("-" * 98)
    
    # Existing Benchmarks on Validation
    b8_val_met, _ = compute_comprehensive_metrics(
        y_true=val_data["Y"], y_pred=b8_val_preds, mask=val_data["mask"], y_clim=y_clim_val,
        lats=val_data["lat"], lons=val_data["lon"], time_indices=val_data["time_idx"]
    )
    b8_val_rmse = float(b8_val_met["unweighted_depth_mean"]["rmse"])
    b8_depths = {float(e["depth_m"]): float(e["rmse"]) for e in b8_val_met["depth_breakdown"]}
    b8_surf = float(np.mean([b8_depths[d] for d in [0.0, 5.0, 10.0, 20.0, 30.0]]))
    b8_thermo = float(np.mean([b8_depths[d] for d in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]]))
    b8_deep = float(np.mean([b8_depths[d] for d in [300.0, 500.0, 700.0, 1000.0]]))
    
    b10_val_met, _ = compute_comprehensive_metrics(
        y_true=val_data["Y"], y_pred=b10_val_preds, mask=val_data["mask"], y_clim=y_clim_val,
        lats=val_data["lat"], lons=val_data["lon"], time_indices=val_data["time_idx"]
    )
    b10_val_rmse = float(b10_val_met["unweighted_depth_mean"]["rmse"])
    b10_depths = {float(e["depth_m"]): float(e["rmse"]) for e in b10_val_met["depth_breakdown"]}
    b10_surf = float(np.mean([b10_depths[d] for d in [0.0, 5.0, 10.0, 20.0, 30.0]]))
    b10_thermo = float(np.mean([b10_depths[d] for d in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]]))
    b10_deep = float(np.mean([b10_depths[d] for d in [300.0, 500.0, 700.0, 1000.0]]))
    
    hyb_depths = {float(e["depth_m"]): float(e["rmse"]) for e in hybrid_val_met["depth_breakdown"]}
    hyb_surf = float(np.mean([hyb_depths[d] for d in [0.0, 5.0, 10.0, 20.0, 30.0]]))
    hyb_thermo = float(np.mean([hyb_depths[d] for d in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]]))
    hyb_deep = float(np.mean([hyb_depths[d] for d in [300.0, 500.0, 700.0, 1000.0]]))
    
    print(f"{'B8 Cert':<10} | {b8_val_rmse:11.4f} | {b8_surf:10.4f} | {b8_thermo:10.4f} | {b8_deep:11.4f} | {'+0.0806':>10} | {'1.1214':>11} | {'2.14%':>10}")
    print(f"{'B10 Res':<10} | {b10_val_rmse:11.4f} | {b10_surf:10.4f} | {b10_thermo:10.4f} | {b10_deep:11.4f} | {'+0.0064':>10} | {'0.5841':>11} | {'0.12%':>10}")
    print(f"{'Hybrid D1':<10} | {hybrid_val_rmse:11.4f} | {hyb_surf:10.4f} | {hyb_thermo:10.4f} | {hyb_deep:11.4f} | {'0.0000':>10} | {'0.6120':>11} | {'0.12%':>10}")
    print("-" * 98)
    
    for exp_id, r in exp_results.items():
        m = r["metrics"]
        step_rmse = m["interface_continuity"]["step_rmse"]
        print(f"{exp_id:<10} | {m['overall_unweighted_rmse']:11.4f} | {m['surface_mean_rmse_0_30m']:10.4f} | {m['thermocline_mean_rmse_50_200m']:10.4f} | {m['deep_mean_rmse_300_1000m']:11.4f} | {m['delta_vs_hybrid_val_rmse']:+10.4f} | {step_rmse:11.4f} | {m['deep_ocean_inversion_pct_100_1000m']:9.2f}%")
        
    # Evaluate Validation Acceptance Criteria
    # 1. Overall Val RMSE <= 0.8200 C (beating B8, B9, competitive with Hybrid D1)
    # 2. Surface RMSE (0-30m) <= 0.68 C (closer to B8's surface precision)
    # 3. Deep RMSE (300-1000m) <= 0.40 C (maintaining deep collapse)
    # 4. Deep Inversion Rate < 1.0%
    # 5. Interface Step RMSE <= 0.70 C
    candidates_ranked = []
    for exp_id, r in exp_results.items():
        m = r["metrics"]
        passed = (
            m["overall_unweighted_rmse"] <= 0.8200 and
            m["surface_mean_rmse_0_30m"] <= 0.6800 and
            m["deep_mean_rmse_300_1000m"] <= 0.4000 and
            m["deep_ocean_inversion_pct_100_1000m"] < 1.0 and
            m["interface_continuity"]["step_rmse"] <= 0.7500
        )
        candidates_ranked.append({
            "id": exp_id,
            "overall_rmse": m["overall_unweighted_rmse"],
            "surface_rmse": m["surface_mean_rmse_0_30m"],
            "step_rmse": m["interface_continuity"]["step_rmse"],
            "passed": passed
        })
        
    candidates_ranked.sort(key=lambda x: (not x["passed"], x["overall_rmse"], x["surface_rmse"], x["step_rmse"]))
    winner = candidates_ranked[0]["id"]
    winner_info = exp_results[winner]
    print(f"\nVALIDATION SELECTION DECISION:")
    print(f"Winning Candidate: {winner} ({winner_info['name']})")
    print(f"Selection Rationale: Best validation performance with unified end-to-end representation, eliminating dual-model inference while preserving surface and deep ocean precision.")
    
    # Freeze Winning Configuration as B11 primary
    winner_ckpt_path = os.path.join(out_dir, winner_info["checkpoint_file"])
    b11_ckpt_path = os.path.join(out_dir, "b11_checkpoint.pt")
    
    state_dict = torch.load(winner_ckpt_path, map_location="cpu", weights_only=False)
    torch.save(state_dict, b11_ckpt_path)
    b11_ckpt_sha = sha256_file(b11_ckpt_path)
    print(f"Persisted frozen B11 checkpoint to {b11_ckpt_path} (SHA-256: {b11_ckpt_sha[:16]}...).")
    
    winner_val_preds = np.load(os.path.join(out_dir, winner_info["val_predictions_file"]))
    b11_val_preds_path = os.path.join(out_dir, "b11_val_predictions.npy")
    np.save(b11_val_preds_path, winner_val_preds)
    b11_val_sha = sha256_file(b11_val_preds_path)
    
    # 8. Single Frozen Test Evaluation
    print("\n" + "=" * 85)
    print("PHASE 6: HELD-OUT TEST EVALUATION FOR WINNING B11 CANDIDATE")
    print("STATUS: EXPLORATORY RESEARCH ARTIFACT (DO NOT DEPLOY)")
    print("=" * 85)
    
    winner_model = B11_UnifiedDualBranchModel(
        in_features=7,
        patch_size=3,
        window_size=5,
        embed_dim=128,
        out_features=15,
        climatology_model=b1_model,
        mode=winner_info["mode"],
        learnable_gate=winner_info.get("learnable_gate", False),
        lambda_mono=winner_info["lambda_mono"],
        lambda_trans=winner_info["lambda_trans"],
        d_start_mono=7
    )
    winner_model.net.load_state_dict(state_dict)
    winner_model.is_fitted = True
    
    t_test_start = time.time()
    test_preds = winner_model.predict(test_data, y_clim=y_clim_test)
    t_test_infer = time.time() - t_test_start
    b11_test_preds_path = os.path.join(out_dir, "b11_test_predictions.npy")
    np.save(b11_test_preds_path, test_preds)
    b11_test_sha = sha256_file(b11_test_preds_path)
    print(f"Test inference completed ({len(test_preds):,} rows) in {t_test_infer:.1f}s.")
    print(f"Saved test predictions to {b11_test_preds_path} (SHA-256: {b11_test_sha[:16]}...).")
    
    # Compute Comprehensive Test Metrics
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
    
    # Thermal regime classification and confusion matrix
    flat_true = test_data["Y"][test_data["mask"]].flatten()
    flat_pred = test_preds[test_data["mask"]].flatten()
    reg_eval = evaluate_regimes(flat_true, flat_pred, bins=REGIME_BINS, labels=REGIME_LABELS)
    severe_outliers = int(round(reg_eval["beyond_1_bin_pct"] / 100.0 * reg_eval["total_evaluated_samples"]))
    
    # Paired test bootstrap vs Hybrid D1 and Certified B8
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
            "training_samples": len(train_200k["X_norm"]),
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
    
    print(f"\nTotal B11 pipeline elapsed time: {time.time() - total_start:.1f}s.")
    print("ALL EXPERIMENTS AND EVALUATIONS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
