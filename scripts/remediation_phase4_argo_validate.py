"""
scripts/remediation_phase4_argo_validate.py

Phase 4 Remediation: Physically Consistent TEOS-10 ARGO Observational Validation.

Key Physical & QC Corrections (resolving CRIT-03, MAJ-02, MAJ-03, MAJ-07):
1. Pressure -> Geometric Depth: Uses exact latitude-dependent TEOS-10 gravity
   conversion z = -gsw.z_from_p(pres, lat) in metres (never renaming dbar as m).
2. In-Situ Temperature -> Potential Temperature: Uses official TEOS-10
   (gsw 3.6.23) with each observation's actual salinity, in-situ temperature,
   pressure, longitude, and latitude:
     SA     = gsw.SA_from_SP(psal, pres, lon, lat)
     theta0 = gsw.pt0_from_t(SA, temp, pres)   # ref pressure p_r = 0 dbar
   Zero constant-offset shortcuts. Missing or bad salinity (psal NaN or
   psal_qc not in {1,2}) is explicitly counted and excluded from TEOS-10 matchups
   (with exact counts documented).
3. Full Multi-Field QC Distributions reconstructed for BOTH 2021 and 2019:
   temp_qc, pres_qc, psal_qc, position_qc, time_qc.
4. Explicit comparison of QC selection tiers:
   - Tier 1 (Temp-QC-only + finite TEOS-10 inputs): temp_qc in {1,2} & finite pres/psal
   - Tier 2 (Strict Multi-Field QC, AUTHORITATIVE): temp_qc, pres_qc, psal_qc,
     position_qc, time_qc all in {1,2} (excludes position_qc=8!)
   - Explicit separate audit of position_qc == 8 records (stage counts & RMSE sensitivity).
5. Three Strictly Separated Observational Comparisons on canonical basins (77.5 E split):
   - Comparison A: GLORYS12V1 vs. ARGO (ASSIMILATION-CONSISTENCY RESIDUAL — NON-INDEPENDENT,
     because GLORYS12V1 assimilates Argo profiles!)
   - Comparison B: Corrected ML Models (Frozen B8, B9_corr, B10_corr, Hybrid_D1_corr, B11_corr)
     vs. Independent In-Situ ARGO Potential Temperature (theta0)
   - Comparison C: Corrected ML Models vs. GLORYS12V1 at Identical ARGO Coordinates

Outputs:
  - results/remediation/argo/argo_teos10_collocated_2021_full_year_strict_qc.csv
  - results/remediation/argo/argo_teos10_collocated_2021_evalA_strict_qc.csv
  - results/remediation/argo/argo_teos10_collocated_2019_evalA_strict_qc.csv
  - results/remediation/argo_physical_validation.json
"""

import os
import sys
import json
import hashlib
import datetime
import numpy as np
import pandas as pd
import xarray as xr
import gsw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS
from preprocessing.remediation_basins import get_basin_masks, BASIN_DEFINITIONS

ARGO_RAW_DIR = os.path.join(ROOT, "data", "raw", "argo_remediation")
ARGO_OUT_DIR = os.path.join(ROOT, "results", "remediation", "argo")
PRED_DIR = os.path.join(ROOT, "results", "remediation", "predictions")
os.makedirs(ARGO_OUT_DIR, exist_ok=True)

# Same canonical depth tolerances (m) applied now to TRUE geometric depth z (m)!
DEPTH_TOLERANCES_M = np.array(
    [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0],
    dtype=np.float64,
)
MAX_SPATIAL_DIST_KM = 25.0
GOOD_QC = {"1", "2"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def norm_qc(series):
    s = series.fillna("MISSING").astype(str).str.strip()
    return s.replace({"": "MISSING", "nan": "MISSING", "NaN": "MISSING", "None": "MISSING"})


def qc_distribution(series):
    vc = series.value_counts(dropna=False)
    return {str(k): int(v) for k, v in sorted(vc.items(), key=lambda x: str(x[0]))}


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def eval_pair(y_pred, y_ref):
    e = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_ref, dtype=np.float64)
    if len(e) == 0:
        return {"n": 0, "rmse": None, "mae": None, "bias": None, "r": None}
    rmse = float(np.sqrt(np.mean(e * e)))
    mae = float(np.mean(np.abs(e)))
    bias = float(np.mean(e))
    r = float(np.corrcoef(y_pred, y_ref)[0, 1]) if len(e) > 1 and np.std(y_pred) > 0 and np.std(y_ref) > 0 else None
    return {
        "n": int(len(e)),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "bias": round(bias, 6),
        "r": round(r, 6) if r is not None else None,
    }


def eval_grouped_rmse(df, pred_col, ref_col, group_col):
    g_rmses = []
    for _, grp in df.groupby(group_col, sort=False):
        e = grp[pred_col].to_numpy(dtype=np.float64) - grp[ref_col].to_numpy(dtype=np.float64)
        g_rmses.append(float(np.sqrt(np.mean(e * e))))
    arr = np.asarray(g_rmses, dtype=np.float64)
    return {
        "n_groups": int(len(arr)),
        "mean_rmse": round(float(np.mean(arr)), 6),
        "median_rmse": round(float(np.median(arr)), 6),
        "std_rmse": round(float(np.std(arr, ddof=1)), 6) if len(arr) > 1 else 0.0,
    }


def load_horizon_grid_predictions(prefix):
    """Loads Zarr targets/masks and maps flat prediction arrays back onto [T, 15, 101, 241] grid lookup."""
    ds_s = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{prefix}_surface.zarr"), consolidated=True)
    ds_t = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{prefix}_target.zarr"), consolidated=True)
    times = pd.to_datetime(ds_s.time.values).strftime("%Y-%m-%d").tolist()
    date_to_t = {d: i for i, d in enumerate(times)}
    geo = ds_t["geographic_ocean_mask"].values.astype(bool)
    dmk = ds_t["depth_valid_mask"].values.astype(bool)
    sv = np.all(ds_s["surface_validity_mask"].values.astype(bool), axis=-1)
    tv = ds_t["target_validity_mask"].values.astype(bool)
    thetao = ds_t["thetao"].values.astype(np.float32)
    ds_s.close()
    ds_t.close()

    # Build exact column-offset index map [T, 101, 241] -> flat_row_index (-1 if invalid)
    n_days = len(times)
    col_map = np.full((n_days, len(CANONICAL_LATS), len(CANONICAL_LONS)), -1, dtype=np.int32)
    off = 0
    for t_i in range(n_days):
        li, lo = np.where(geo & sv[t_i])
        n_c = len(li)
        col_map[t_i, li, lo] = np.arange(off, off + n_c, dtype=np.int32)
        off += n_c

    pred_files = {
        "b8": f"b8_frozen_{prefix}_predictions.npy",
        "b9_corr": f"b9_corr_seed42_{prefix}_predictions.npy",
        "b10_corr": f"b10_corr_seed42_{prefix}_predictions.npy",
        "hybrid_d1_corr": f"hybrid_d1_corr_seed42_{prefix}_predictions.npy",
        "b11_corr": f"b11_corr_seed42_{prefix}_predictions.npy",
        "b1_corr": f"b1_corr_{prefix}_predictions.npy",
    }
    preds = {}
    pred_shas = {}
    for k, fn in pred_files.items():
        p = os.path.join(PRED_DIR, fn)
        preds[k] = np.load(p)
        assert len(preds[k]) == off, f"Row count mismatch for {fn}: {len(preds[k])} vs {off}"
        pred_shas[k] = {"file": os.path.relpath(p, ROOT), "sha256": sha256_file(p)}

    return {
        "date_to_t": date_to_t,
        "geo": geo,
        "dmk": dmk,
        "tv": tv,
        "thetao": thetao,
        "col_map": col_map,
        "preds": preds,
        "pred_shas": pred_shas,
    }


def collocate_and_validate_period(label, raw_csv_path, grid_bundle, save_strict_csv_path, date_cutoff=None):
    print(f"\n{'='*80}\nTEOS-10 ARGO VALIDATION: {label}\n{'='*80}")
    df = pd.read_csv(
        raw_csv_path,
        dtype={
            "platform_number": str, "time": str,
            "pres_qc": str, "temp_qc": str, "psal_qc": str, "position_qc": str, "time_qc": str,
        },
        low_memory=False,
    )
    if date_cutoff is not None:
        df = df[df["time"].str.slice(0, 10) <= date_cutoff].copy()

    n_stage1 = len(df)
    for col in ["temp_qc", "pres_qc", "psal_qc", "position_qc", "time_qc"]:
        df[col] = norm_qc(df[col])

    # Numeric coercion
    for col in ["latitude", "longitude", "pres", "temp", "psal"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Full unfiltered QC distributions (Stage 1)
    qc_dist = {
        col: qc_distribution(df[col])
        for col in ["temp_qc", "pres_qc", "psal_qc", "position_qc", "time_qc"]
    }
    n_missing_psal = int(df["psal"].isna().sum())
    n_missing_temp = int(df["temp"].isna().sum())
    n_missing_pres = int(df["pres"].isna().sum())
    n_pos_qc_8_stage1 = int((df["position_qc"] == "8").sum())
    n_good_temp_pos8 = int((df["temp_qc"].isin(GOOD_QC) & (df["position_qc"] == "8")).sum())
    n_good_tps_pos8 = int((df["temp_qc"].isin(GOOD_QC) & df["pres_qc"].isin(GOOD_QC) & df["psal_qc"].isin(GOOD_QC) & (df["position_qc"] == "8")).sum())

    print(f"  Stage 1 unfiltered rows: {n_stage1:,} | missing psal={n_missing_psal:,}, pos_qc=8={n_pos_qc_8_stage1:,}")

    # Define two QC tiers + position_qc=8 sensitivity subset
    finite_teos_inputs = (
        df["latitude"].notna() & df["longitude"].notna() &
        df["pres"].notna() & (df["pres"] >= 0.0) &
        df["temp"].notna() & df["psal"].notna() & (df["psal"] >= 0.0) & (df["psal"] <= 45.0)
    )
    tier1_mask = df["temp_qc"].isin(GOOD_QC) & finite_teos_inputs
    tier2_strict_mask = (
        df["temp_qc"].isin(GOOD_QC) &
        df["pres_qc"].isin(GOOD_QC) &
        df["psal_qc"].isin(GOOD_QC) &
        df["position_qc"].isin(GOOD_QC) &
        df["time_qc"].isin(GOOD_QC) &
        finite_teos_inputs
    )
    tier2_plus_pos8_mask = (
        df["temp_qc"].isin(GOOD_QC) &
        df["pres_qc"].isin(GOOD_QC) &
        df["psal_qc"].isin(GOOD_QC) &
        df["position_qc"].isin({"1", "2", "8"}) &
        df["time_qc"].isin(GOOD_QC) &
        finite_teos_inputs
    )

    def run_collocation_for_mask(subset_mask, tier_name):
        sub = df[subset_mask].copy()
        n_s2 = len(sub)

        # Exact TEOS-10 physical conversions (gsw)
        lat_v = sub["latitude"].to_numpy(dtype=np.float64)
        lon_v = sub["longitude"].to_numpy(dtype=np.float64)
        pres_v = sub["pres"].to_numpy(dtype=np.float64)
        temp_v = sub["temp"].to_numpy(dtype=np.float64)
        psal_v = sub["psal"].to_numpy(dtype=np.float64)

        # 1. Exact latitude-dependent geometric depth (positive downward, metres)
        depth_m = -gsw.z_from_p(pres_v, lat_v)
        # 2. Absolute Salinity (g/kg) & Potential Temperature referenced to p_r = 0 dbar (deg C)
        SA = gsw.SA_from_SP(psal_v, pres_v, lon_v, lat_v)
        theta0 = gsw.pt0_from_t(SA, temp_v, pres_v)

        teos_ok = np.isfinite(depth_m) & np.isfinite(SA) & np.isfinite(theta0)
        sub = sub[teos_ok].copy()
        sub["depth_m_teos10"] = depth_m[teos_ok]
        sub["absolute_salinity_g_kg"] = SA[teos_ok]
        sub["potential_temp_teos10"] = theta0[teos_ok]
        sub["adiabatic_diff_T_minus_theta"] = sub["temp"].to_numpy(dtype=np.float64) - sub["potential_temp_teos10"].to_numpy(dtype=np.float64)
        sub["pres_minus_depth_m"] = sub["pres"].to_numpy(dtype=np.float64) - sub["depth_m_teos10"].to_numpy(dtype=np.float64)

        # Map calendar day -> t_idx
        sub["date_str"] = sub["time"].str.slice(0, 10)
        sub["t_idx"] = sub["date_str"].map(grid_bundle["date_to_t"])
        sub = sub[sub["t_idx"].notna()].copy()
        sub["t_idx"] = sub["t_idx"].astype(np.int32)

        # Nearest canonical 0.25 deg grid cell & haversine distance <= 25 km
        li = np.clip(np.rint((sub["latitude"].to_numpy(dtype=np.float64) - 5.0) / 0.25).astype(np.int32), 0, len(CANONICAL_LATS) - 1)
        lo = np.clip(np.rint((sub["longitude"].to_numpy(dtype=np.float64) - 45.0) / 0.25).astype(np.int32), 0, len(CANONICAL_LONS) - 1)
        dist_km = haversine_km(sub["latitude"].to_numpy(dtype=np.float64), sub["longitude"].to_numpy(dtype=np.float64), CANONICAL_LATS[li], CANONICAL_LONS[lo])
        flat_col = grid_bundle["col_map"][sub["t_idx"].to_numpy(), li, lo]

        valid_col = (dist_km <= MAX_SPATIAL_DIST_KM) & (flat_col >= 0)
        sub = sub[valid_col].copy()
        li = li[valid_col]; lo = lo[valid_col]; dist_km = dist_km[valid_col]; flat_col = flat_col[valid_col]
        n_s3 = len(sub)

        # Match TRUE geometric depth (depth_m_teos10) to canonical depths within DEPTH_TOLERANCES_M
        z_arr = sub["depth_m_teos10"].to_numpy(dtype=np.float64)
        diffs = np.abs(z_arr[:, None] - CANONICAL_DEPTHS[None, :].astype(np.float64))
        d_idx = np.argmin(diffs, axis=1)
        min_dz = diffs[np.arange(len(z_arr)), d_idx]
        t_arr = sub["t_idx"].to_numpy()
        valid_depth_target = (
            (min_dz <= DEPTH_TOLERANCES_M[d_idx]) &
            grid_bundle["dmk"][d_idx, li, lo] &
            grid_bundle["tv"][t_arr, d_idx, li, lo] &
            np.isfinite(grid_bundle["thetao"][t_arr, d_idx, li, lo])
        )
        sub = sub[valid_depth_target].copy()
        li = li[valid_depth_target]; lo = lo[valid_depth_target]
        d_idx = d_idx[valid_depth_target]; min_dz = min_dz[valid_depth_target]
        dist_km = dist_km[valid_depth_target]; flat_col = flat_col[valid_depth_target]
        t_arr = t_arr[valid_depth_target]
        n_s4 = len(sub)

        sub["grid_lat_idx"] = li
        sub["grid_lon_idx"] = lo
        sub["grid_lat"] = CANONICAL_LATS[li]
        sub["grid_lon"] = CANONICAL_LONS[lo]
        sub["spatial_dist_km"] = dist_km
        sub["canonical_depth_idx"] = d_idx
        sub["canonical_depth_m"] = CANONICAL_DEPTHS[d_idx]
        sub["depth_diff_m"] = min_dz
        sub["flat_col_idx"] = flat_col
        sub["argo_id"] = sub["platform_number"].astype(str)
        sub["profile_id"] = sub["argo_id"] + "_" + sub["time"].str.slice(0, 16)

        # Stage 5: Deduplicate by minimum |Delta z| per (profile_id, canonical_depth_idx)
        sub_dedup = (
            sub.sort_values("depth_diff_m", kind="mergesort")
               .groupby(["profile_id", "canonical_depth_idx"], sort=False)
               .first()
               .reset_index()
        )
        n_s5 = len(sub_dedup)

        # Attach GLORYS thetao and all corrected model predictions
        ti_d = sub_dedup["t_idx"].to_numpy()
        di_d = sub_dedup["canonical_depth_idx"].to_numpy()
        li_d = sub_dedup["grid_lat_idx"].to_numpy()
        lo_d = sub_dedup["grid_lon_idx"].to_numpy()
        fc_d = sub_dedup["flat_col_idx"].to_numpy()

        sub_dedup["glorys_thetao"] = grid_bundle["thetao"][ti_d, di_d, li_d, lo_d]
        for mk, parr in grid_bundle["preds"].items():
            sub_dedup[f"{mk}_thetao"] = parr[fc_d, di_d]

        # Canonical mutually exclusive 77.5 E sub-basin assignment (0 overlap, 0 unassigned)
        as_m, bob_m = get_basin_masks(sub_dedup["latitude"].to_numpy(), sub_dedup["longitude"].to_numpy())
        sub_dedup["basin"] = np.where(as_m, "arabian_sea", "bay_of_bengal")

        # Evaluate Strictly Separated Comparisons A, B, C
        y_theta = sub_dedup["potential_temp_teos10"].to_numpy(dtype=np.float64)
        y_insitu = sub_dedup["temp"].to_numpy(dtype=np.float64)
        y_glorys = sub_dedup["glorys_thetao"].to_numpy(dtype=np.float64)

        def full_model_stats(pred_col, ref_col):
            yv = sub_dedup[pred_col].to_numpy(dtype=np.float64)
            rv = sub_dedup[ref_col].to_numpy(dtype=np.float64)
            d_arr = sub_dedup["canonical_depth_m"].to_numpy()
            surf_m = d_arr <= 30.0
            thermo_m = (d_arr >= 50.0) & (d_arr <= 200.0)
            deep_m = d_arr >= 300.0
            per_d = {}
            for z_val in CANONICAL_DEPTHS:
                zm = (d_arr == z_val)
                per_d[f"{float(z_val):.1f}"] = eval_pair(yv[zm], rv[zm])
            return {
                "point_level": eval_pair(yv, rv),
                "profile_level": eval_grouped_rmse(sub_dedup, pred_col, ref_col, "profile_id"),
                "float_level": eval_grouped_rmse(sub_dedup, pred_col, ref_col, "argo_id"),
                "layers": {
                    "surface_0_30m": eval_pair(yv[surf_m], rv[surf_m]),
                    "thermocline_50_200m": eval_pair(yv[thermo_m], rv[thermo_m]),
                    "deep_300_1000m": eval_pair(yv[deep_m], rv[deep_m]),
                },
                "basins_canonical_77_5E": {
                    "arabian_sea": eval_pair(yv[as_m], rv[as_m]),
                    "bay_of_bengal": eval_pair(yv[bob_m], rv[bob_m]),
                },
                "per_depth": per_d,
            }

        # Comparison A: GLORYS vs ARGO (Assimilation-Consistency Residual — NON-INDEPENDENT)
        comp_a = full_model_stats("glorys_thetao", "potential_temp_teos10")
        # Diagnostic: GLORYS vs unconverted in-situ temp (to show exact TEOS-10 physical impact!)
        comp_a_unconverted_deep = eval_pair(y_glorys[sub_dedup["canonical_depth_m"] == 1000.0], y_insitu[sub_dedup["canonical_depth_m"] == 1000.0])
        comp_a_teos10_1000m = eval_pair(y_glorys[sub_dedup["canonical_depth_m"] == 1000.0], y_theta[sub_dedup["canonical_depth_m"] == 1000.0])

        # Comparison B: ML Models vs Independent In-Situ ARGO potential_temp_teos10
        comp_b = {
            mk: full_model_stats(f"{mk}_thetao", "potential_temp_teos10")
            for mk in ["b8", "b9_corr", "b10_corr", "hybrid_d1_corr", "b11_corr", "b1_corr"]
        }

        # Comparison C: ML Models vs GLORYS12V1 at Identical ARGO Coordinates
        comp_c = {
            mk: full_model_stats(f"{mk}_thetao", "glorys_thetao")
            for mk in ["b8", "b9_corr", "b10_corr", "hybrid_d1_corr", "b11_corr", "b1_corr"]
        }

        # TEOS-10 physical conversion diagnostics by depth
        teos_diag = {}
        for z_val in CANONICAL_DEPTHS:
            zm = (sub_dedup["canonical_depth_m"] == z_val)
            if zm.sum() > 0:
                teos_diag[f"{float(z_val):.1f}"] = {
                    "n": int(zm.sum()),
                    "mean_T_minus_theta_C": round(float(sub_dedup.loc[zm, "adiabatic_diff_T_minus_theta"].mean()), 5),
                    "mean_pres_minus_depth_m": round(float(sub_dedup.loc[zm, "pres_minus_depth_m"].mean()), 3),
                }

        funnel = {
            "stage1_unfiltered_erddap": n_stage1,
            "stage2_qc_and_finite_teos10": n_s2,
            "stage3_valid_ocean_col_le_25km": n_s3,
            "stage4_depth_tolerance_matches": n_s4,
            "stage5_deduplicated_matchups": n_s5,
            "unique_profiles": int(sub_dedup["profile_id"].nunique()),
            "unique_floats": int(sub_dedup["argo_id"].nunique()),
            "arabian_sea_matchups_le_77_5E": int(as_m.sum()),
            "bay_of_bengal_matchups_gt_77_5E": int(bob_m.sum()),
            "unassigned_basin_matchups": int(n_s5 - int(as_m.sum()) - int(bob_m.sum())),
            "stage5_position_qc_8_count": int((sub_dedup["position_qc"] == "8").sum()),
        }
        print(
            f"  [{tier_name:24s}] Stage5={n_s5:,} ({funnel['unique_profiles']:,} prof, {funnel['unique_floats']} flt, pos8={funnel['stage5_position_qc_8_count']}) | "
            f"GLORYS={comp_a['point_level']['rmse']:.4f} | B8={comp_b['b8']['point_level']['rmse']:.4f} | "
            f"B9={comp_b['b9_corr']['point_level']['rmse']:.4f} | B10={comp_b['b10_corr']['point_level']['rmse']:.4f} | "
            f"HybD1={comp_b['hybrid_d1_corr']['point_level']['rmse']:.4f} | B11={comp_b['b11_corr']['point_level']['rmse']:.4f}"
        )
        return sub_dedup, {
            "funnel": funnel,
            "teos10_diagnostics_by_depth": teos_diag,
            "comparison_A_glorys_vs_argo_assimilation_consistency_NON_INDEPENDENT": comp_a,
            "comparison_A_1000m_adiabatic_proof": {
                "glorys_vs_unconverted_insitu_T_1000m": comp_a_unconverted_deep,
                "glorys_vs_teos10_potential_theta0_1000m": comp_a_teos10_1000m,
            },
            "comparison_B_ml_vs_argo_independent": comp_b,
            "comparison_C_ml_vs_glorys_at_argo_coords": comp_c,
        }

    _, res_tier1 = run_collocation_for_mask(tier1_mask, "Tier1_TempQC_Only")
    df_strict, res_tier2 = run_collocation_for_mask(tier2_strict_mask, "Tier2_Strict_MultiQC")
    _, res_tier2_pos8 = run_collocation_for_mask(tier2_plus_pos8_mask, "Tier2_Plus_PosQC8")

    # Save strict-QC TEOS-10 collocated CSV
    df_strict.to_csv(save_strict_csv_path, index=False)
    strict_sha = sha256_file(save_strict_csv_path)

    return {
        "raw_unfiltered_csv": {"path": os.path.relpath(raw_csv_path, ROOT), "sha256": sha256_file(raw_csv_path)},
        "strict_qc_collocated_csv": {"path": os.path.relpath(save_strict_csv_path, ROOT), "sha256": strict_sha},
        "source_unfiltered_qc_audit": {
            "n_unfiltered_rows": n_stage1,
            "missing_counts": {"temp": n_missing_temp, "pres": n_missing_pres, "psal": n_missing_psal},
            "qc_flag_distributions": qc_dist,
            "position_qc_8_summary": {
                "stage1_total_pos_qc_8": n_pos_qc_8_stage1,
                "stage1_temp_qc_12_and_pos_qc_8": n_good_temp_pos8,
                "stage1_temp_pres_psal_qc_12_and_pos_qc_8": n_good_tps_pos8,
                "stage5_added_matchups_if_pos8_included": res_tier2_pos8["funnel"]["stage5_position_qc_8_count"],
                "policy_decision": "EXCLUDED from authoritative Strict Multi-Field QC (Tier 2) because interpolated/estimated float positions (position_qc=8) introduce spatial collocation uncertainty; sensitivity including pos_qc=8 is reported explicitly.",
                "rmse_sensitivity_b8_strict_vs_plus_pos8": [
                    res_tier2["comparison_B_ml_vs_argo_independent"]["b8"]["point_level"]["rmse"],
                    res_tier2_pos8["comparison_B_ml_vs_argo_independent"]["b8"]["point_level"]["rmse"],
                ],
                "rmse_sensitivity_hybrid_d1_strict_vs_plus_pos8": [
                    res_tier2["comparison_B_ml_vs_argo_independent"]["hybrid_d1_corr"]["point_level"]["rmse"],
                    res_tier2_pos8["comparison_B_ml_vs_argo_independent"]["hybrid_d1_corr"]["point_level"]["rmse"],
                ],
            },
        },
        "tier1_temp_qc_only_teos10": res_tier1,
        "tier2_strict_multifield_qc_teos10_AUTHORITATIVE": res_tier2,
        "tier2_sensitivity_including_pos_qc_8": {
            "funnel": res_tier2_pos8["funnel"],
            "glorys_rmse": res_tier2_pos8["comparison_A_glorys_vs_argo_assimilation_consistency_NON_INDEPENDENT"]["point_level"]["rmse"],
            "ml_vs_argo_point_rmses": {
                mk: res_tier2_pos8["comparison_B_ml_vs_argo_independent"][mk]["point_level"]["rmse"]
                for mk in ["b8", "b9_corr", "b10_corr", "hybrid_d1_corr", "b11_corr"]
            },
        },
    }


def main():
    print("=" * 80)
    print("PHASE 4: PHYSICALLY HARMONIZED TEOS-10 ARGO VALIDATION")
    print("=" * 80)

    raw_2021 = os.path.join(ARGO_RAW_DIR, "argo_unfiltered_teos10_2021_full_year.csv")
    raw_2019 = os.path.join(ARGO_RAW_DIR, "argo_unfiltered_teos10_2019_evalA.csv")

    grid_2021_full = load_horizon_grid_predictions("2021_full_year")
    grid_2021_evalA = load_horizon_grid_predictions("2021_evalA")
    grid_2019_evalA = load_horizon_grid_predictions("2019_evalA")

    r21_full = collocate_and_validate_period(
        "2021_full_year", raw_2021, grid_2021_full,
        os.path.join(ARGO_OUT_DIR, "argo_teos10_collocated_2021_full_year_strict_qc.csv"),
    )
    r21_evalA = collocate_and_validate_period(
        "2021_evalA", raw_2021, grid_2021_evalA,
        os.path.join(ARGO_OUT_DIR, "argo_teos10_collocated_2021_evalA_strict_qc.csv"),
        date_cutoff="2021-09-09",
    )
    r19_evalA = collocate_and_validate_period(
        "2019_evalA", raw_2019, grid_2019_evalA,
        os.path.join(ARGO_OUT_DIR, "argo_teos10_collocated_2019_evalA_strict_qc.csv"),
    )

    out = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "physical_harmonization_protocol": {
            "library": f"gsw (Gibbs-SeaWater TEOS-10) v{gsw.__version__}",
            "target_quantity": "Sea-water potential temperature referenced to surface pressure p_r = 0 dbar (theta0, deg C), matching GLORYS12V1 thetao",
            "inputs": {
                "temp": "in-situ sea-water temperature (ITS-90, deg C)",
                "psal": "practical salinity (PSS-78, PSU)",
                "pres": "sea pressure (dbar; queried over 0..1050 dbar to symmetrically bracket 1000 m geometric depth)",
                "latitude": "degrees North",
                "longitude": "degrees East",
            },
            "equations": [
                "z (m) = -gsw.z_from_p(pres, latitude)  [latitude-dependent gravity-adjusted geometric depth]",
                "SA (g/kg) = gsw.SA_from_SP(psal, pres, longitude, latitude)  [TEOS-10 Absolute Salinity]",
                "theta0 (deg C) = gsw.pt0_from_t(SA, temp, pres)  [TEOS-10 potential temperature at p_r = 0 dbar]",
            ],
            "missing_salinity_handling": "Records with missing/NaN psal or out-of-range psal (<0 or >45 PSU) are excluded from TEOS-10 conversion (no constant temperature or salinity substitution); Strict Multi-Field QC additionally requires psal_qc in {1,2}.",
            "glorys_assimilation_disclosure": (
                "CRITICAL DISCLOSURE: Copernicus GLORYS12V1 (Lellouche et al., 2021) actively assimilates delayed-mode "
                "and near-real-time Argo temperature and salinity profiles via reduced-order Kalman filtering. "
                "Comparison A (GLORYS12V1 vs. ARGO) is therefore an IN-SAMPLE ASSIMILATION-CONSISTENCY RESIDUAL, "
                "NOT an independent out-of-sample observational validation comparable to Comparison B (ML vs. ARGO)."
            ),
            "canonical_basin_definitions": BASIN_DEFINITIONS,
        },
        "periods": {
            "2021_full_year": r21_full,
            "2021_evalA": r21_evalA,
            "2019_evalA": r19_evalA,
        },
    }
    out_path = os.path.join(ROOT, "results", "remediation", "argo_physical_validation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()
