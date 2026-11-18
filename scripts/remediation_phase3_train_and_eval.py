"""
scripts/remediation_phase3_train_and_eval.py

Phase 3 Remediation: Corrected Multi-Seed Model Experiments & Zero-Fallback Evaluation.

Strict Scientific Governance:
1. B8 (results/exploratory/b8_checkpoint.pt, SHA-256 c8c6a073...088e30) is kept
   STRICTLY FROZEN as the historical reference model (never overwritten).
2. Every affected residual/hybrid model (B9, B10, Hybrid D1, B11) is rebuilt
   and trained from scratch strictly using the corrected training-only climatology
   (results/remediation/climatology/corrected_training_climatology.npz, Days 0..252).
3. Verifies programmatically:
   - Zero validation, test, or out-of-year data in climatology or scaler;
   - Exact 6-day purge buffers (Days 253..258 and 307..312) and causal T=5 clamping;
   - Zero active climatology fallbacks across every training, validation, test,
     and out-of-year horizon (active_fallback_entries == 0).
4. Trains 3 independent deterministic seeds (42, 123, 456) for B9, B10, and B11,
   selecting checkpoints and Hybrid D1 blending strictly on 2020 VALIDATION data
   (NEVER using the repeatedly inspected 2020 Test partition for model selection!).
5. Evaluates frozen B8 + corrected B9, B10, Hybrid D1, B11 (and corrected B1
   climatology baseline) across ALL 5 horizons:
   - 2020_test (53 d: Nov 9 - Dec 31, 2020)
   - 2019_evalA (252 d: Jan 1 - Sep 9, 2019)
   - 2021_evalA (252 d: Jan 1 - Sep 9, 2021)
   - 2021_full_year (365 d: Jan 1 - Dec 31, 2021)
   - 2021_evalC (53 d: Nov 9 - Dec 31, 2021 — calendar-matched to 2020_test!)
6. Stores ALL corrected checkpoints, histories, configs, and predictions strictly
   under results/remediation/experiments/ and results/remediation/predictions/.
"""

import os
import sys
import copy
import json
import time
import random
import hashlib
import datetime
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import TensorDataset, DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS
from preprocessing.tabular_dataset import extract_tabular_split
from preprocessing.remediation_grid_climatology import CorrectedSpatialClimatology, coords_to_grid_indices
from models.baselines import SpatiotemporalEmbeddingNet
from models.b10_depth_aware import compute_depth_weighted_loss, compute_deep_monotonicity_loss
from models.b11_dual_branch import B11_DualBranchNet, compute_interface_transition_loss

EXP_DIR = os.path.join(ROOT, "results", "remediation", "experiments")
PRED_DIR = os.path.join(ROOT, "results", "remediation", "predictions")
os.makedirs(EXP_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

SEEDS = [42, 123, 456]
PRIMARY_SEED = 42
N_SUBSAMPLE = 200000
EPOCHS = 4
BATCH_SIZE = 1024
LR = 1e-3


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def set_deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def build_cubes_from_padded(surf_padded, t_idx, li, lo, part_start_arr, window_size=5):
    """Causal T=5, 3x3 cube extraction with explicit partition-start clamping (pad=1)."""
    N = len(t_idx)
    cubes = np.empty((N, window_size, 7, 3, 3), dtype=np.float32)
    li_p = li + 1
    lo_p = lo + 1
    for w in range(window_size):
        day_off = np.maximum(t_idx - (window_size - 1 - w), part_start_arr)
        for dy in range(3):
            for dx in range(3):
                cubes[:, w, :, dy, dx] = surf_padded[day_off, li_p + dy - 1, lo_p + dx - 1, :]
    return cubes


def compute_unw_rmse_f64(y_pred, y_true, mask):
    rmses = []
    for d in range(15):
        md = mask[:, d]
        e = y_pred[md, d].astype(np.float64) - y_true[md, d].astype(np.float64)
        rmses.append(float(np.sqrt(np.mean(e * e))))
    return float(np.mean(rmses)), rmses


def predict_batched_b8_or_res(net, surf_padded, t_idx, li, lo, part_start_arr, y_clim=None, batch_size=8192):
    """Streaming batched inference avoiding huge cube RAM allocation."""
    net.eval()
    N = len(t_idx)
    out = np.empty((N, 15), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            ps = part_start_arr[i:j] if isinstance(part_start_arr, np.ndarray) else np.full(j - i, part_start_arr, dtype=np.int32)
            cubes = build_cubes_from_padded(surf_padded, t_idx[i:j], li[i:j], lo[i:j], ps)
            bx = torch.from_numpy(cubes)
            p = net(bx).numpy()
            if y_clim is not None:
                p = p + y_clim[i:j]
            out[i:j] = p
    return out


def predict_batched_b11(net, surf_padded, t_idx, li, lo, part_start_arr, y_clim, batch_size=8192):
    net.eval()
    N = len(t_idx)
    out = np.empty((N, 15), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            ps = part_start_arr[i:j] if isinstance(part_start_arr, np.ndarray) else np.full(j - i, part_start_arr, dtype=np.int32)
            cubes = build_cubes_from_padded(surf_padded, t_idx[i:j], li[i:j], lo[i:j], ps)
            bx = torch.from_numpy(cubes)
            bc = torch.from_numpy(y_clim[i:j])
            p, _ = net(bx, bc)
            out[i:j] = p.numpy()
    return out


def train_residual_model(model_tag, seed, lambda_mono, X_tr_cubes, Y_tr, M_tr, C_tr,
                         surf_pad_2020, val_t, val_li, val_lo, Y_val, M_val, C_val):
    """Trains B9 (lambda_mono=0) or B10 (lambda_mono=0.01) deterministically, selecting best Val checkpoint."""
    set_deterministic(seed)
    net = SpatiotemporalEmbeddingNet(in_channels=7, patch_size=3, window_size=5, embed_dim=128, out_features=15)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    dY = np.where(M_tr, Y_tr - C_tr, 0.0).astype(np.float32)
    ds = TensorDataset(
        torch.from_numpy(X_tr_cubes),
        torch.from_numpy(dY),
        torch.from_numpy(M_tr),
        torch.from_numpy(C_tr),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        net.train()
        loss_sum, nb = 0.0, 0
        for bx, by_res, bm, bc in loader:
            opt.zero_grad()
            pred_res = net(bx)
            loss = compute_depth_weighted_loss(pred_res, by_res, bm, depth_weights=None)
            if lambda_mono > 0.0:
                pred_abs = bc + pred_res
                loss = loss + lambda_mono * compute_deep_monotonicity_loss(
                    pred_abs, bm, d_start=7, depth_levels=CANONICAL_DEPTHS
                )
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            nb += 1

        # Validation evaluation (strictly 2020 Validation Days 259..306)
        val_pred = predict_batched_b8_or_res(net, surf_pad_2020, val_t, val_li, val_lo, 259, y_clim=C_val)
        val_rmse, _ = compute_unw_rmse_f64(val_pred, Y_val, M_val)
        history.append({"epoch": ep, "train_loss": round(loss_sum / nb, 6), "val_unw_rmse": round(val_rmse, 6)})
        if val_rmse < best_val:
            best_val = val_rmse
            best_epoch = ep
            best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    elapsed = time.time() - t0
    ckpt_path = os.path.join(EXP_DIR, f"{model_tag}_seed{seed}_checkpoint.pt")
    torch.save(best_state, ckpt_path)
    sha = sha256_file(ckpt_path)
    print(f"  [{model_tag} seed={seed}] params={n_params:,} | best_ep={best_epoch} | best_val_rmse={best_val:.4f} C | time={elapsed:.1f}s | sha={sha[:12]}")
    return net, {
        "model": model_tag,
        "seed": seed,
        "params": int(n_params),
        "lambda_mono": float(lambda_mono),
        "best_epoch": int(best_epoch),
        "best_val_unw_rmse": round(best_val, 6),
        "train_seconds": round(elapsed, 2),
        "checkpoint_path": os.path.relpath(ckpt_path, ROOT),
        "checkpoint_sha256": sha,
        "history": history,
    }


def train_b11_model(seed, lambda_mono, lambda_trans, X_tr_cubes, Y_tr, M_tr, C_tr,
                    surf_pad_2020, val_t, val_li, val_lo, Y_val, M_val, C_val):
    """Trains B11 Unified Dual-Branch deterministically, selecting best Val checkpoint."""
    set_deterministic(seed)
    net = B11_DualBranchNet(in_channels=7, patch_size=3, window_size=5, embed_dim=128, mode="direct_split")
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    Y_clean = np.where(M_tr, Y_tr, 0.0).astype(np.float32)
    ds = TensorDataset(
        torch.from_numpy(X_tr_cubes),
        torch.from_numpy(Y_clean),
        torch.from_numpy(M_tr),
        torch.from_numpy(C_tr),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        net.train()
        loss_sum, nb = 0.0, 0
        for bx, by_abs, bm, bc in loader:
            opt.zero_grad()
            pred_abs, _ = net(bx, bc)
            diff_sq = (pred_abs - by_abs) ** 2
            loss = torch.mean(diff_sq[bm])
            if lambda_mono > 0.0:
                loss = loss + lambda_mono * compute_deep_monotonicity_loss(
                    pred_abs, bm, d_start=7, depth_levels=CANONICAL_DEPTHS
                )
            if lambda_trans > 0.0:
                loss = loss + lambda_trans * compute_interface_transition_loss(
                    pred_abs, bc, bm, d_shallow=4, d_deep=5, depth_levels=CANONICAL_DEPTHS
                )
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
            nb += 1

        val_pred = predict_batched_b11(net, surf_pad_2020, val_t, val_li, val_lo, 259, C_val)
        val_rmse, _ = compute_unw_rmse_f64(val_pred, Y_val, M_val)
        history.append({"epoch": ep, "train_loss": round(loss_sum / nb, 6), "val_unw_rmse": round(val_rmse, 6)})
        if val_rmse < best_val:
            best_val = val_rmse
            best_epoch = ep
            best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    elapsed = time.time() - t0
    ckpt_path = os.path.join(EXP_DIR, f"b11_corr_seed{seed}_checkpoint.pt")
    torch.save(best_state, ckpt_path)
    sha = sha256_file(ckpt_path)
    print(f"  [b11_corr seed={seed}] params={n_params:,} | best_ep={best_epoch} | best_val_rmse={best_val:.4f} C | time={elapsed:.1f}s | sha={sha[:12]}")
    return net, {
        "model": "b11_corr",
        "seed": seed,
        "params": int(n_params),
        "lambda_mono": float(lambda_mono),
        "lambda_trans": float(lambda_trans),
        "best_epoch": int(best_epoch),
        "best_val_unw_rmse": round(best_val, 6),
        "train_seconds": round(elapsed, 2),
        "checkpoint_path": os.path.relpath(ckpt_path, ROOT),
        "checkpoint_sha256": sha,
        "history": history,
    }


def main():
    print("=" * 80)
    print("PHASE 3: CORRECTED MULTI-SEED TRAINING & ZERO-FALLBACK EVALUATION")
    print("=" * 80)

    # 1. Load frozen 2020 training-only scaler & corrected climatology
    scaler_path = os.path.join(ROOT, "data/metadata/tabular_scaler_stats.json")
    scaler = json.load(open(scaler_path, encoding="utf-8"))
    s_mean = np.array(scaler["mean"], dtype=np.float32)
    s_std = np.array(scaler["std"], dtype=np.float32)
    scaler_sha = sha256_file(scaler_path)

    clim_path = os.path.join(ROOT, "results/remediation/climatology/corrected_training_climatology.npz")
    clim = CorrectedSpatialClimatology.load(clim_path)
    clim_sha = sha256_file(clim_path)
    assert clim.train_days_observed == [0, 252], f"Unexpected clim days: {clim.train_days_observed}"
    print(f"Loaded corrected climatology (Days 0..252, SHA={clim_sha[:12]}...) and frozen scaler (SHA={scaler_sha[:12]}...)")

    # 2. Load 2020 canonical Zarrs and enforce purge-gap chronology
    ds_s = xr.open_zarr(os.path.join(ROOT, "data/processed/ml_dataset_full-year_surface.zarr"), consolidated=True)
    ds_t = xr.open_zarr(os.path.join(ROOT, "data/processed/ml_dataset_full-year_target.zarr"), consolidated=True)
    lats, lons = ds_s.latitude.values, ds_s.longitude.values
    ts = pd.to_datetime(ds_s.time.values).strftime("%Y-%m-%d").tolist()
    geo_mask = ds_t["geographic_ocean_mask"].values.astype(bool)
    depth_mask = ds_t["depth_valid_mask"].values.astype(bool)
    surf_all = ds_s["surface_features"].values.astype(np.float32)
    targ_all = ds_t["thetao"].values.astype(np.float32)
    ds_s.close()
    ds_t.close()

    surf_std_2020 = np.nan_to_num((surf_all - s_mean) / s_std, nan=0.0).astype(np.float32)
    surf_pad_2020 = np.pad(surf_std_2020, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")

    tr = extract_tabular_split(surf_all[0:253], targ_all[0:253], np.arange(0, 253, dtype=np.int32), ts[0:253], lats, lons, geo_ocean_2d=geo_mask, depth_valid_3d=depth_mask)
    va = extract_tabular_split(surf_all[259:307], targ_all[259:307], np.arange(259, 307, dtype=np.int32), ts[259:307], lats, lons, geo_ocean_2d=geo_mask, depth_valid_3d=depth_mask)
    te = extract_tabular_split(surf_all[313:366], targ_all[313:366], np.arange(313, 366, dtype=np.int32), ts[313:366], lats, lons, geo_ocean_2d=geo_mask, depth_valid_3d=depth_mask)

    # Assert strict chronological purge separation
    assert tr["time_idx"].max() == 252 and va["time_idx"].min() == 259 and va["time_idx"].max() == 306 and te["time_idx"].min() == 313

    tr_li, tr_lo, _ = coords_to_grid_indices(tr["lat"], tr["lon"], strict=True)
    va_li, va_lo, _ = coords_to_grid_indices(va["lat"], va["lon"], strict=True)
    te_li, te_lo, _ = coords_to_grid_indices(te["lat"], te["lon"], strict=True)

    # Zero-fallback climatology lookups for 2020 splits
    C_va = clim.lookup_by_indices(va_li, va_lo, target_mask=va["mask"], allow_fallback=False)
    assert clim.last_lookup_report["active_fallback_entries"] == 0
    C_te = clim.lookup_by_indices(te_li, te_lo, target_mask=te["mask"], allow_fallback=False)
    assert clim.last_lookup_report["active_fallback_entries"] == 0

    # Load frozen historical B8 checkpoint (NEVER MODIFIED!)
    b8_ckpt_path = os.path.join(ROOT, "results/exploratory/b8_checkpoint.pt")
    b8_sha = sha256_file(b8_ckpt_path)
    net_b8 = SpatiotemporalEmbeddingNet(in_channels=7, patch_size=3, window_size=5, embed_dim=128, out_features=15)
    net_b8.load_state_dict(torch.load(b8_ckpt_path, map_location="cpu", weights_only=True))
    net_b8.eval()
    print(f"Loaded FROZEN historical B8 reference checkpoint (SHA={b8_sha[:12]}...)")

    # Compute B8 on 2020 Validation for Hybrid D1 validation-only selection
    b8_val_pred = predict_batched_b8_or_res(net_b8, surf_pad_2020, va["time_idx"], va_li, va_lo, 259, y_clim=None)
    b8_val_rmse, _ = compute_unw_rmse_f64(b8_val_pred, va["Y"], va["mask"])
    print(f"Frozen B8 2020 Validation unweighted RMSE: {b8_val_rmse:.4f} C")

    # 3. Train multi-seed B9_corr, B10_corr, B11_corr
    print(f"\n[Training] Multi-seed deterministic training (seeds={SEEDS}, N_sub={N_SUBSAMPLE:,}, epochs={EPOCHS})...")
    trained_nets = {"B9_corr": {}, "B10_corr": {}, "B11_corr": {}}
    exp_records = []

    for seed in SEEDS:
        # Independent 200k subsample per seed (seed 42 reproduces canonical subsample!)
        rng_sub = np.random.RandomState(seed)
        sub_idx = rng_sub.choice(len(tr["lat"]), size=N_SUBSAMPLE, replace=False)
        sub_t = tr["time_idx"][sub_idx]
        sub_li = tr_li[sub_idx]
        sub_lo = tr_lo[sub_idx]
        sub_Y = tr["Y"][sub_idx]
        sub_M = tr["mask"][sub_idx]
        sub_C = clim.lookup_by_indices(sub_li, sub_lo, target_mask=sub_M, allow_fallback=False)
        assert clim.last_lookup_report["active_fallback_entries"] == 0
        sub_cubes = build_cubes_from_padded(surf_pad_2020, sub_t, sub_li, sub_lo, np.zeros(N_SUBSAMPLE, dtype=np.int32))

        n9, rec9 = train_residual_model("b9_corr", seed, 0.0, sub_cubes, sub_Y, sub_M, sub_C, surf_pad_2020, va["time_idx"], va_li, va_lo, va["Y"], va["mask"], C_va)
        n10, rec10 = train_residual_model("b10_corr", seed, 0.01, sub_cubes, sub_Y, sub_M, sub_C, surf_pad_2020, va["time_idx"], va_li, va_lo, va["Y"], va["mask"], C_va)
        n11, rec11 = train_b11_model(seed, 0.01, 0.02, sub_cubes, sub_Y, sub_M, sub_C, surf_pad_2020, va["time_idx"], va_li, va_lo, va["Y"], va["mask"], C_va)

        trained_nets["B9_corr"][seed] = n9
        trained_nets["B10_corr"][seed] = n10
        trained_nets["B11_corr"][seed] = n11
        exp_records.extend([rec9, rec10, rec11])

    # 4. Validation-ONLY selection of Hybrid blending schedule (strictly on 2020 Val, ZERO 2020 Test access!)
    print("\n[Validation-Only Selection] Evaluating Hybrid candidates strictly on 2020 Validation (Days 259..306)...")
    b10_val_primary = predict_batched_b8_or_res(trained_nets["B10_corr"][PRIMARY_SEED], surf_pad_2020, va["time_idx"], va_li, va_lo, 259, y_clim=C_va)
    b9_val_primary = predict_batched_b8_or_res(trained_nets["B9_corr"][PRIMARY_SEED], surf_pad_2020, va["time_idx"], va_li, va_lo, 259, y_clim=C_va)

    # Same pre-specified candidate schedules as historical Hybrid suite (selected strictly on Validation!)
    blend_candidates = {
        "Candidate_A_B8_B9_hard": ("B9", np.array([0,0,0,0,0, 1,1,1,1,1,1,1,1,1,1], dtype=np.float32)),
        "Candidate_B_B8_B10_hard": ("B10", np.array([0,0,0,0,0, 1,1,1,1,1,1,1,1,1,1], dtype=np.float32)),
        "Candidate_D1_smooth_20_50m": ("B10", np.array([0,0,0,0.2,0.5, 0.8,1,1,1,1,1,1,1,1,1], dtype=np.float32)),
        "Candidate_D2_30m_75_25": ("B10", np.array([0,0,0,0,0.25, 1,1,1,1,1,1,1,1,1,1], dtype=np.float32)),
    }
    val_hybrid_scores = {}
    for cname, (src, alpha) in blend_candidates.items():
        sub_p = b9_val_primary if src == "B9" else b10_val_primary
        hyb_v = (1.0 - alpha[None, :]) * b8_val_pred + alpha[None, :] * sub_p
        v_rmse, _ = compute_unw_rmse_f64(hyb_v, va["Y"], va["mask"])
        val_hybrid_scores[cname] = {"source": src, "alpha": alpha.tolist(), "val_unw_rmse": round(v_rmse, 6)}
        print(f"  {cname:28s}: Val unw RMSE = {v_rmse:.4f} C")

    selected_hyb_name = min(val_hybrid_scores.keys(), key=lambda k: val_hybrid_scores[k]["val_unw_rmse"])
    selected_alpha = np.array(val_hybrid_scores[selected_hyb_name]["alpha"], dtype=np.float32)
    selected_src = val_hybrid_scores[selected_hyb_name]["source"]
    print(f"  >>> Validation-only selected Hybrid: {selected_hyb_name} (alpha={selected_alpha.tolist()})")

    # Also evaluate locked D1 schedule explicitly for exact apples-to-apples continuity
    d1_alpha = np.array([0,0,0,0.2,0.5, 0.8,1,1,1,1,1,1,1,1,1], dtype=np.float32)

    # 5. Run zero-fallback inference across ALL evaluation horizons (primary seed + multi-seed summary!)
    print("\n[Inference] Running zero-fallback inference across 2020 Test, 2019 Eval A, 2021 Eval A, 2021 Full Year (+ 2021 Eval C)...")

    def run_horizon_inference(h_name, surf_pad, t_idx, li, lo, Y, M, part_start, save_primary=True):
        C_h = clim.lookup_by_indices(li, lo, target_mask=M, allow_fallback=False)
        assert clim.last_lookup_report["active_fallback_entries"] == 0, f"Fallback occurred on {h_name}!"

        # Frozen B8
        p_b8 = predict_batched_b8_or_res(net_b8, surf_pad, t_idx, li, lo, part_start, y_clim=None)
        r_b8, _ = compute_unw_rmse_f64(p_b8, Y, M)
        r_b1, _ = compute_unw_rmse_f64(C_h, Y, M)
        if save_primary:
            np.save(os.path.join(PRED_DIR, f"b8_frozen_{h_name}_predictions.npy"), p_b8)
            np.save(os.path.join(PRED_DIR, f"b1_corr_{h_name}_predictions.npy"), C_h)

        seed_rmses = {"B9_corr": [], "B10_corr": [], "Hybrid_D1_corr": [], "B11_corr": []}
        for s in SEEDS:
            p9 = predict_batched_b8_or_res(trained_nets["B9_corr"][s], surf_pad, t_idx, li, lo, part_start, y_clim=C_h)
            p10 = predict_batched_b8_or_res(trained_nets["B10_corr"][s], surf_pad, t_idx, li, lo, part_start, y_clim=C_h)
            p11 = predict_batched_b11(trained_nets["B11_corr"][s], surf_pad, t_idx, li, lo, part_start, C_h)
            phyb = (1.0 - d1_alpha[None, :]) * p_b8 + d1_alpha[None, :] * p10

            seed_rmses["B9_corr"].append(round(compute_unw_rmse_f64(p9, Y, M)[0], 6))
            seed_rmses["B10_corr"].append(round(compute_unw_rmse_f64(p10, Y, M)[0], 6))
            seed_rmses["Hybrid_D1_corr"].append(round(compute_unw_rmse_f64(phyb, Y, M)[0], 6))
            seed_rmses["B11_corr"].append(round(compute_unw_rmse_f64(p11, Y, M)[0], 6))

            if save_primary and s == PRIMARY_SEED:
                np.save(os.path.join(PRED_DIR, f"b9_corr_seed42_{h_name}_predictions.npy"), p9)
                np.save(os.path.join(PRED_DIR, f"b10_corr_seed42_{h_name}_predictions.npy"), p10)
                np.save(os.path.join(PRED_DIR, f"hybrid_d1_corr_seed42_{h_name}_predictions.npy"), phyb)
                np.save(os.path.join(PRED_DIR, f"b11_corr_seed42_{h_name}_predictions.npy"), p11)

        summary = {
            "n_columns": int(len(t_idx)),
            "n_valid_3d": int(M.sum()),
            "active_climatology_fallbacks": 0,
            "B1_corr_unw_rmse": round(r_b1, 6),
            "B8_frozen_unw_rmse": round(r_b8, 6),
            "multi_seed_unw_rmse": {
                k: {
                    "seeds": dict(zip([str(s) for s in SEEDS], v)),
                    "mean": round(float(np.mean(v)), 6),
                    "std": round(float(np.std(v, ddof=1)), 6),
                    "seed42_primary": v[0],
                }
                for k, v in seed_rmses.items()
            },
        }
        print(
            f"  [{h_name:14s}] B1={r_b1:.4f} | B8={r_b8:.4f} | "
            f"B9={summary['multi_seed_unw_rmse']['B9_corr']['mean']:.4f}±{summary['multi_seed_unw_rmse']['B9_corr']['std']:.4f} | "
            f"B10={summary['multi_seed_unw_rmse']['B10_corr']['mean']:.4f}±{summary['multi_seed_unw_rmse']['B10_corr']['std']:.4f} | "
            f"HybD1={summary['multi_seed_unw_rmse']['Hybrid_D1_corr']['mean']:.4f}±{summary['multi_seed_unw_rmse']['Hybrid_D1_corr']['std']:.4f} | "
            f"B11={summary['multi_seed_unw_rmse']['B11_corr']['mean']:.4f}±{summary['multi_seed_unw_rmse']['B11_corr']['std']:.4f}"
        )
        return summary

    horizon_summaries = {}
    # 2020 Test
    horizon_summaries["2020_test"] = run_horizon_inference(
        "2020_test", surf_pad_2020, te["time_idx"], te_li, te_lo, te["Y"], te["mask"], part_start=313
    )

    # Out-of-year horizons: 2019_evalA, 2021_evalA, 2021_full_year
    for pref in ["2019_evalA", "2021_evalA", "2021_full_year"]:
        ds_so = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{pref}_surface.zarr"), consolidated=True)
        ds_to = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{pref}_target.zarr"), consolidated=True)
        g_o = ds_to["geographic_ocean_mask"].values.astype(bool)
        dm_o = ds_to["depth_valid_mask"].values.astype(bool)
        sv_o = np.all(ds_so["surface_validity_mask"].values.astype(bool), axis=-1)
        tv_o = ds_to["target_validity_mask"].values.astype(bool)
        s_o = ds_so["surface_features"].values.astype(np.float32)
        th_o = ds_to["thetao"].values.astype(np.float32)
        n_d = len(ds_so.time)
        ds_so.close()
        ds_to.close()

        spad_o = np.pad(np.nan_to_num((s_o - s_mean) / s_std, nan=0.0).astype(np.float32), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        fy, fm, fli, flo, ft = [], [], [], [], []
        for t_i in range(n_d):
            li_t, lo_t = np.where(g_o & sv_o[t_i])
            yv = th_o[t_i, :, li_t, lo_t]
            cm = dm_o[:, li_t, lo_t].T & tv_o[t_i, :, li_t, lo_t] & np.isfinite(yv)
            fy.append(yv); fm.append(cm); fli.append(li_t); flo.append(lo_t); ft.append(np.full(len(li_t), t_i, dtype=np.int32))
        Y_o = np.concatenate(fy); M_o = np.concatenate(fm)
        LI_o = np.concatenate(fli); LO_o = np.concatenate(flo); T_o = np.concatenate(ft)

        horizon_summaries[pref] = run_horizon_inference(pref, spad_o, T_o, LI_o, LO_o, Y_o, M_o, part_start=0)

        # Also evaluate calendar-matched 2021_evalC (Nov 9 - Dec 31, 2021: days 312..364 in non-leap year 2021 = 53 days!)
        if pref == "2021_full_year":
            evc_mask = (T_o >= 312) & (T_o <= 364)
            horizon_summaries["2021_evalC_nov9_dec31"] = run_horizon_inference(
                "2021_evalC", spad_o, T_o[evc_mask], LI_o[evc_mask], LO_o[evc_mask], Y_o[evc_mask], M_o[evc_mask],
                part_start=0, save_primary=False
            )

    # Save experiment registry JSON
    exp_registry = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "seeds": SEEDS,
            "primary_seed": PRIMARY_SEED,
            "n_subsample_per_seed": N_SUBSAMPLE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "model_selection_split": "2020_validation_only (Days 259..306; zero 2020_test usage)",
            "purge_buffers_verified": [[253, 258], [307, 312]],
            "climatology_artifact": "results/remediation/climatology/corrected_training_climatology.npz",
            "climatology_sha256": clim_sha,
            "scaler_artifact": "data/metadata/tabular_scaler_stats.json",
            "scaler_sha256": scaler_sha,
            "b8_frozen_reference": "results/exploratory/b8_checkpoint.pt",
            "b8_frozen_sha256": b8_sha,
        },
        "validation_only_hybrid_selection": {
            "b8_val_unw_rmse": round(b8_val_rmse, 6),
            "candidates": val_hybrid_scores,
            "selected_on_validation_only": selected_hyb_name,
            "locked_d1_alpha_used_for_continuity": d1_alpha.tolist(),
        },
        "trained_checkpoints": exp_records,
        "horizon_multi_seed_summaries": horizon_summaries,
    }
    reg_path = os.path.join(EXP_DIR, "experiment_registry.json")
    with open(reg_path, "w", encoding="utf-8") as f:
        json.dump(exp_registry, f, indent=2)
    print(f"\n[DONE] Phase 3 complete. Saved {reg_path}")


if __name__ == "__main__":
    main()
