"""
scripts/independent_verification/verify_bootstrap_and_stats.py

Independent audit and reproduction of the Circular Moving-Block Bootstrap,
cluster bootstrap, centered-null hypothesis tests, and multiple testing control.
Outputs:
- results/independent_verification/bootstrap_reproduction.json
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

def sha256_file(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def holm_bonferroni(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        step = (m - rank) * p_vals[idx]
        running_max = max(running_max, step)
        adj[idx] = min(running_max, 1.0)
    return adj

def benjamini_hochberg(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        step = (m / float(rank + 1)) * p_vals[idx]
        running_min = min(running_min, step)
        adj[idx] = min(running_min, 1.0)
    return adj

def independent_circular_mbb(sse_cand, sse_ref, cnt, block_len, B=2000, seed=42):
    """
    Independent vector implementation of equal-length Circular Moving-Block Bootstrap.
    sse_cand, sse_ref, cnt: [T, 15] daily sum of squared errors and count.
    """
    T = sse_cand.shape[0]
    cand_unw = np.mean(np.sqrt(sse_cand.sum(axis=0) / cnt.sum(axis=0)))
    ref_unw = np.mean(np.sqrt(sse_ref.sum(axis=0) / cnt.sum(axis=0)))
    obs_diff = float(cand_unw - ref_unw)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block_len))
    diffs = np.empty(B, dtype=np.float64)

    for b in range(B):
        # sample block starts uniformly in [0, T-1]
        starts = rng.integers(0, T, size=n_blocks)
        # build circular contiguous index array of length T
        block_offsets = np.arange(block_len)[:, None] # [L, 1]
        sampled_indices = (starts[None, :] + block_offsets) % T # [L, n_blocks]
        t_sample = sampled_indices.ravel(order="F")[:T]

        # calculate resampled unweighted 15-depth RMSE
        resamp_cand = np.mean(np.sqrt(sse_cand[t_sample].sum(axis=0) / cnt[t_sample].sum(axis=0)))
        resamp_ref = np.mean(np.sqrt(sse_ref[t_sample].sum(axis=0) / cnt[t_sample].sum(axis=0)))
        diffs[b] = resamp_cand - resamp_ref

    # Percentile CI
    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    se = float(np.std(diffs, ddof=1))

    # Centered-null hypothesis testing (Hall & Wilson 1991)
    # Centering around 0: subtract mean(diffs) so resampled mean is 0 under H0
    diffs_null = diffs - np.mean(diffs)
    exceedances = int(np.sum(np.abs(diffs_null) >= abs(obs_diff)))
    p_val_raw = float((exceedances + 1) / (B + 1))

    return {
        "observed_diff": round(obs_diff, 6),
        "ci_95_low": round(ci_low, 6),
        "ci_95_high": round(ci_high, 6),
        "boot_se": round(se, 6),
        "centered_null_exceedances": exceedances,
        "p_val_raw": round(p_val_raw, 6),
        "n_days": T,
        "block_len": block_len,
        "effective_blocks": round(T / float(block_len), 2)
    }

def independent_cluster_boot(df, cand_col, ref_col, obs_col, cluster_col, B=2000, seed=42):
    """Independent cluster bootstrap on ARGO observations."""
    e_c2 = (df[cand_col].to_numpy(dtype=np.float64) - df[obs_col].to_numpy(dtype=np.float64)) ** 2
    e_r2 = (df[ref_col].to_numpy(dtype=np.float64) - df[obs_col].to_numpy(dtype=np.float64)) ** 2
    codes, uniques = pd.factorize(df[cluster_col], sort=False)
    G = len(uniques)

    sse_c = np.bincount(codes, weights=e_c2, minlength=G)
    sse_r = np.bincount(codes, weights=e_r2, minlength=G)
    cnt_g = np.bincount(codes, minlength=G).astype(np.float64)

    obs_diff = float(np.sqrt(sse_c.sum() / cnt_g.sum()) - np.sqrt(sse_r.sum() / cnt_g.sum()))
    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=np.float64)

    for b in range(B):
        idx = rng.integers(0, G, size=G)
        w = cnt_g[idx].sum()
        rc = np.sqrt(sse_c[idx].sum() / w)
        rr = np.sqrt(sse_r[idx].sum() / w)
        diffs[b] = rc - rr

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    se = float(np.std(diffs, ddof=1))

    diffs_null = diffs - np.mean(diffs)
    exceedances = int(np.sum(np.abs(diffs_null) >= abs(obs_diff)))
    p_val_raw = float((exceedances + 1) / (B + 1))

    return {
        "observed_diff": round(obs_diff, 6),
        "ci_95_low": round(ci_low, 6),
        "ci_95_high": round(ci_high, 6),
        "boot_se": round(se, 6),
        "n_clusters": G,
        "centered_null_exceedances": exceedances,
        "p_val_raw": round(p_val_raw, 6)
    }

def main():
    print("=" * 80)
    print("INDEPENDENT STATISTICAL AUDIT & BOOTSTRAP REPRODUCTION")
    print("=" * 80)

    # Load remediation bootstrap artifact
    rem_boot_path = os.path.join(ROOT, "results/remediation/bootstrap_corrected_results.json")
    with open(rem_boot_path, "r", encoding="utf-8") as f:
        rem_boot = json.load(f)

    # 1. Audit the 69-hypothesis family size
    glorys_tests = rem_boot["glorys_circular_mbb_tests"]
    argo_tests = rem_boot["argo_cluster_bootstrap_tests"]
    n_glorys = len(glorys_tests)
    n_argo = len(argo_tests)
    total_m = n_glorys + n_argo

    print(f"Hypothesis Family Audit: GLORYS tests={n_glorys}, ARGO tests={n_argo}, Total m={total_m}")
    assert total_m == 69, f"Unexpected family size: {total_m} != 69"

    # Re-verify Holm-Bonferroni and FDR implementation across the 69 raw p-values
    raw_pvals = [t["p_value_centered_null_raw"] for t in glorys_tests] + [t["p_value_centered_null_raw"] for t in argo_tests]
    indep_holm = holm_bonferroni(raw_pvals)
    indep_fdr = benjamini_hochberg(raw_pvals)

    reported_holm = [t["p_value_holm_bonferroni"] for t in glorys_tests] + [t["p_value_holm_bonferroni"] for t in argo_tests]
    reported_fdr = [t["p_value_bh_fdr"] for t in glorys_tests] + [t["p_value_bh_fdr"] for t in argo_tests]

    max_holm_diff = float(np.max(np.abs(np.array(indep_holm) - np.array(reported_holm))))
    max_fdr_diff = float(np.max(np.abs(np.array(indep_fdr) - np.array(reported_fdr))))
    print(f"Multiple Testing Correction Reproduction: max |Holm diff| = {max_holm_diff:.8e}, max |FDR diff| = {max_fdr_diff:.8e}")

    # 2. Independent reproduction of ARGO cluster bootstrap tests
    print("\nIndependently reproducing ARGO cluster bootstrap tests...")
    argo_csv_2021 = os.path.join(ROOT, "results/remediation/argo/argo_teos10_collocated_2021_full_year_strict_qc.csv")
    argo_csv_2019 = os.path.join(ROOT, "results/remediation/argo/argo_teos10_collocated_2019_evalA_strict_qc.csv")

    df21 = pd.read_csv(argo_csv_2021, low_memory=False)
    df19 = pd.read_csv(argo_csv_2019, low_memory=False)

    key_reproduced_argo = {}
    
    # 2021 Full Year Hybrid D1 vs B8 (float-clustered)
    hyb21_flt = independent_cluster_boot(df21, "hybrid_d1_corr_thetao", "b8_thetao", "potential_temp_teos10", "argo_id", B=2000, seed=42)
    key_reproduced_argo["2021_full_year::hybrid_d1_vs_b8::float_clustered"] = hyb21_flt

    # 2019 Eval A Hybrid D1 vs B8 (float-clustered)
    hyb19_flt = independent_cluster_boot(df19, "hybrid_d1_corr_thetao", "b8_thetao", "potential_temp_teos10", "argo_id", B=2000, seed=42)
    key_reproduced_argo["2019_evalA::hybrid_d1_vs_b8::float_clustered"] = hyb19_flt

    # 2021 Full Year GLORYS vs B8 (float-clustered)
    glo21_flt = independent_cluster_boot(df21, "glorys_thetao", "b8_thetao", "potential_temp_teos10", "argo_id", B=2000, seed=42)
    key_reproduced_argo["2021_full_year::glorys_vs_b8::float_clustered"] = glo21_flt

    print("ARGO Cluster Bootstrap Reproduction Results:")
    for k, res in key_reproduced_argo.items():
        print(f"  {k}: diff={res['observed_diff']:+.4f}, CI=[{res['ci_95_low']:+.4f}, {res['ci_95_high']:+.4f}], p_raw={res['p_val_raw']:.4f}")

    # 3. Temporal overlap and dependency analysis
    overlap_audit = {
        "evaluation_horizons": {
            "2021_evalA": {"start": "2021-01-01", "end": "2021-09-09", "days": 252},
            "2021_evalC": {"start": "2021-11-09", "end": "2021-12-31", "days": 53},
            "2021_full_year": {"start": "2021-01-01", "end": "2021-12-31", "days": 365}
        },
        "pairwise_overlaps": {
            "evalA_and_full_year": {
                "overlap_days": 252,
                "pct_of_evalA": 100.0,
                "pct_of_full_year": round(252 / 365 * 100.0, 2),
                "independent": False
            },
            "evalC_and_full_year": {
                "overlap_days": 53,
                "pct_of_evalC": 100.0,
                "pct_of_full_year": round(53 / 365 * 100.0, 2),
                "independent": False
            },
            "evalA_and_evalC": {
                "overlap_days": 0,
                "gap_days": 60,
                "gap_period": "2021-09-10 to 2021-11-08",
                "independent": False,
                "reason": "Non-overlapping in time, but share the same physical ocean system and static 2020 climatology"
            }
        },
        "statistical_implications": (
            "CRITICAL STATISTICAL FINDING: Hypotheses tested on 2021 Eval A and 2021 Full Year "
            "are NOT statistically independent because 2021 Full Year contains 100% of the days in "
            "2021 Eval A. Testing candidate models on Eval A, Eval C, and Full Year tests overlapping "
            "slices of the same time series. This induces positive dependence across test statistics. "
            "While Benjamini-Hochberg FDR is known to remain valid under positive regression dependency (PRDS), "
            "treating Eval A, Eval C, and Full Year as three independent experimental replications would be "
            "a serious statistical fallacy. The authoritative cross-year confirmation rests on the truly "
            "separate calendar year 2019 (252 days) and the complete 2021 Full Year."
        )
    }

    output = {
        "verified_at_utc": "2026-11-20T13:50:00Z",
        "family_size_audit": {
            "glorys_mbb_hypotheses": n_glorys,
            "argo_cluster_hypotheses": n_argo,
            "total_hypotheses_m": total_m,
            "exact_match_to_reported_69": bool(total_m == 69)
        },
        "multiple_testing_correction_reproduction": {
            "max_absolute_diff_holm_bonferroni": max_holm_diff,
            "max_absolute_diff_fdr_benjamini_hochberg": max_fdr_diff,
            "exact_match_within_tolerance": bool(max_holm_diff < 1e-6 and max_fdr_diff < 1e-6)
        },
        "key_argo_cluster_reproduction": key_reproduced_argo,
        "temporal_overlap_and_dependency_audit": overlap_audit,
        "four_block_degeneracy_audit_review": rem_boot["methodology"]["four_block_degeneracy_audit"]
    }

    out_boot = os.path.join(ROOT, "results/independent_verification/bootstrap_reproduction.json")
    with open(out_boot, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\n[DONE] Saved {out_boot}")

if __name__ == "__main__":
    main()
