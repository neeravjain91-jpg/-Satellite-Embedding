"""Unit tests for metrics engine guards and canonical grid helpers."""

import numpy as np
import pytest

from models.metrics_engine import (
    compute_block_bootstrap_ci,
    compute_comprehensive_metrics,
    compute_single_depth_metrics,
)
from preprocessing.canonical_grid import (
    CANONICAL_DEPTHS,
    CANONICAL_LATS,
    CANONICAL_LONS,
    create_canonical_surface_dataset,
    create_canonical_target_dataset,
    get_region_mask,
    validate_canonical_coords,
)


def test_single_depth_metrics_empty_mask_and_zero_weights():
    y = np.array([25.0, 26.0, 27.0])
    p = np.array([25.5, 26.5, 27.5])

    empty_res = compute_single_depth_metrics(y, p, mask=[False, False, False])
    assert empty_res["n_valid"] == 0
    assert np.isnan(empty_res["rmse"])

    res = compute_single_depth_metrics(y, p, mask=[True, True, True], y_clim=y + 1.0)
    assert res["rmse"] == 0.5
    assert res["bias"] == 0.5
    assert res["r2"] == 0.75
    assert res["corr"] == 1.0

    with pytest.raises(ValueError, match="strictly positive"):
        compute_single_depth_metrics(y, p, mask=[True, True, False], weights=[0.0, 0.0, 5.0])


def test_block_bootstrap_ci_is_deterministic_without_mutating_global_rng():
    rng = np.random.default_rng(0)
    n = 20
    n_depths = len(CANONICAL_DEPTHS)
    y_true = rng.normal(20.0, 2.0, size=(n, n_depths))
    y_pred = y_true + 0.5
    mask = np.ones((n, n_depths), dtype=bool)
    time_idx = np.arange(313, 313 + n)

    np.random.seed(12345)
    before = np.random.random()

    np.random.seed(12345)
    ci1, overall1 = compute_block_bootstrap_ci(
        y_true, y_pred, mask, time_idx, block_length_days=5, n_bootstraps=40, random_seed=7, return_overall=True
    )
    after = np.random.random()

    assert after == before
    ci2, overall2 = compute_block_bootstrap_ci(
        y_true, y_pred, mask, time_idx, block_length_days=5, n_bootstraps=40, random_seed=7, return_overall=True
    )
    assert ci1 == ci2
    assert overall1 == overall2

    with pytest.raises(ValueError, match="at least one timestamp"):
        compute_block_bootstrap_ci(y_true[:0], y_pred[:0], mask[:0], np.array([]))


def test_comprehensive_metrics_regional_and_seasonal_keys():
    n = 10
    n_depths = len(CANONICAL_DEPTHS)
    y_true = np.full((n, n_depths), 25.0)
    y_pred = np.full((n, n_depths), 25.25)
    y_clim = np.full((n, n_depths), 26.0)
    mask = np.ones((n, n_depths), dtype=bool)
    lats = np.linspace(8.0, 22.0, n)
    lons = np.linspace(55.0, 92.0, n)
    time_idx = np.array([315, 320, 325, 330, 335, 344, 348, 352, 356, 360])

    result, df_depths = compute_comprehensive_metrics(
        y_true, y_pred, mask, y_clim, lats=lats, lons=lons, time_indices=time_idx
    )
    assert len(df_depths) == n_depths
    assert result["unweighted_depth_mean"]["rmse"] == 0.25
    assert "arabian_sea" in result["regions"]
    assert "bay_of_bengal" in result["regions"]
    assert "late_fall_nov" in result["seasons"]
    assert "early_winter_dec" in result["seasons"]


def test_canonical_grid_masks_and_dataset_validation():
    full_mask = get_region_mask("entire_domain")
    as_mask = get_region_mask("arabian_sea")
    bob_mask = get_region_mask("bay_of_bengal")

    assert full_mask.shape == (len(CANONICAL_LATS), len(CANONICAL_LONS))
    assert full_mask.all()
    assert (as_mask | bob_mask).all()

    with pytest.raises(KeyError, match="Unknown region"):
        get_region_mask("pacific")

    with pytest.raises(ValueError, match="1D"):
        get_region_mask("arabian_sea", lats=np.zeros((2, 2)), lons=CANONICAL_LONS)

    ds_surf = create_canonical_surface_dataset(["2020-01-01"])
    ok_s, errs_s = validate_canonical_coords(ds_surf, expect_depth=False)
    assert ok_s and errs_s == []

    ds_targ = create_canonical_target_dataset(["2020-01-01"])
    ok_t, errs_t = validate_canonical_coords(ds_targ, expect_depth=True)
    assert ok_t and errs_t == []

    ok_bad, errs_bad = validate_canonical_coords(ds_surf, expect_depth=True)
    assert not ok_bad
    assert any("depth" in e.lower() for e in errs_bad)
