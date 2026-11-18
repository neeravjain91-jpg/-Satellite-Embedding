"""
tests/test_remediation_climatology.py

Exhaustive unit tests for Phase 1 (coordinate grid indexing & climatology
serialization) and Phase 6 (canonical mutually exclusive sub-basin masks).

Covers all mandatory Phase 1 requirements:
- Integer latitudes
- Fractional latitudes (0.25, 0.50, 0.75)
- Integer longitudes
- Fractional longitudes (0.25, 0.50, 0.75)
- Grid boundaries (5.00 N, 30.00 N, 45.00 E, 105.00 E)
- All 12,038 geographic ocean cells
- Save/load .npz round-trip integrity
- Explicit missing-coordinate handling & zero silent fallbacks
- Mutually exclusive, exhaustive sub-basin masks (Arabian Sea & Bay of Bengal)
"""

import os
import sys
import tempfile
import numpy as np
import pytest
import xarray as xr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS
from preprocessing.remediation_grid_climatology import (
    coords_to_grid_indices,
    grid_indices_to_coords,
    CorrectedSpatialClimatology,
    GRID_H,
    GRID_W,
    GRID_D,
)
from preprocessing.remediation_basins import get_basin_masks, get_canonical_grid_basin_masks


def _load_geo_ocean_mask():
    zarr_path = os.path.join(ROOT, "data", "processed", "ml_dataset_full-year_target.zarr")
    ds = xr.open_zarr(zarr_path, consolidated=True)
    geo = ds["geographic_ocean_mask"].values.astype(bool)
    ds.close()
    return geo


def test_integer_latitudes_roundtrip():
    int_lats = np.array([lat for lat in CANONICAL_LATS if abs(lat % 1.0) < 1e-6])
    lons = np.full_like(int_lats, 65.0)
    li, lo, fid = coords_to_grid_indices(int_lats, lons, strict=True)
    li2, lo2, lat2, lon2 = grid_indices_to_coords(fid)
    assert len(np.unique(fid)) == len(int_lats)
    assert np.array_equal(li, li2) and np.array_equal(lo, lo2)
    assert np.allclose(lat2, int_lats) and np.allclose(lon2, lons)


def test_fractional_latitudes_roundtrip_no_collision():
    frac_lats = np.array([lat for lat in CANONICAL_LATS if abs(lat % 1.0) >= 1e-6])
    assert len(frac_lats) == 75
    lons = np.full_like(frac_lats, 65.25)
    li, lo, fid = coords_to_grid_indices(frac_lats, lons, strict=True)
    li2, lo2, lat2, lon2 = grid_indices_to_coords(fid)
    assert len(np.unique(fid)) == len(frac_lats)
    assert np.array_equal(li, li2) and np.array_equal(lo, lo2)
    assert np.allclose(lat2, frac_lats) and np.allclose(lon2, lons)


def test_integer_and_fractional_longitudes_roundtrip():
    int_lons = np.array([lon for lon in CANONICAL_LONS if abs(lon % 1.0) < 1e-6])
    frac_lons = np.array([lon for lon in CANONICAL_LONS if abs(lon % 1.0) >= 1e-6])
    assert len(int_lons) == 61 and len(frac_lons) == 180
    for arr in (int_lons, frac_lons):
        lats = np.full_like(arr, 12.75)
        li, lo, fid = coords_to_grid_indices(lats, arr, strict=True)
        _, _, lat2, lon2 = grid_indices_to_coords(fid)
        assert len(np.unique(fid)) == len(arr)
        assert np.allclose(lat2, lats) and np.allclose(lon2, arr)


def test_grid_boundaries():
    b_lats = np.array([5.0, 5.0, 30.0, 30.0, 17.5, 5.25, 29.75])
    b_lons = np.array([45.0, 105.0, 45.0, 105.0, 77.5, 45.25, 104.75])
    li, lo, fid = coords_to_grid_indices(b_lats, b_lons, strict=True)
    assert li[0] == 0 and lo[0] == 0
    assert li[3] == GRID_H - 1 and lo[3] == GRID_W - 1
    _, _, lat2, lon2 = grid_indices_to_coords(fid)
    assert np.allclose(lat2, b_lats) and np.allclose(lon2, b_lons)

    # Out-of-bounds must raise ValueError
    with pytest.raises(ValueError):
        coords_to_grid_indices(np.array([4.75]), np.array([65.0]), strict=True)
    with pytest.raises(ValueError):
        coords_to_grid_indices(np.array([15.10]), np.array([65.0]), strict=True)


def test_full_grid_and_all_12038_ocean_cells_bijection():
    lat_g, lon_g = np.meshgrid(CANONICAL_LATS, CANONICAL_LONS, indexing="ij")
    li, lo, fid = coords_to_grid_indices(lat_g.ravel(), lon_g.ravel(), strict=True)
    assert len(fid) == GRID_H * GRID_W == 24341
    assert len(np.unique(fid)) == 24341
    _, _, lat2, lon2 = grid_indices_to_coords(fid)
    assert np.allclose(lat2, lat_g.ravel()) and np.allclose(lon2, lon_g.ravel())

    geo = _load_geo_ocean_mask()
    assert int(geo.sum()) == 12038
    oc_li, oc_lo = np.where(geo)
    oc_lats, oc_lons = CANONICAL_LATS[oc_li], CANONICAL_LONS[oc_lo]
    li_o, lo_o, fid_o = coords_to_grid_indices(oc_lats, oc_lons, strict=True)
    assert len(np.unique(fid_o)) == 12038
    assert np.array_equal(li_o, oc_li) and np.array_equal(lo_o, oc_lo)


def test_climatology_fit_save_load_roundtrip_and_missing_coord_handling():
    # Create synthetic data covering integer and fractional latitudes
    test_lats = np.array([5.0, 5.25, 5.50, 5.75, 12.75, 29.75], dtype=np.float32)
    test_lons = np.array([45.0, 45.25, 65.50, 77.50, 88.75, 104.75], dtype=np.float32)
    N = len(test_lats)
    Y = np.arange(N * GRID_D, dtype=np.float32).reshape(N, GRID_D) * 0.1 + 10.0
    M = np.ones((N, GRID_D), dtype=bool)
    train_data = {
        "time_idx": np.zeros(N, dtype=np.int32),
        "lat": test_lats,
        "lon": test_lons,
        "Y": Y,
        "mask": M,
    }

    clim = CorrectedSpatialClimatology(max_allowed_train_day=252).fit_from_training_split(train_data)
    pred = clim.predict({"lat": test_lats, "lon": test_lons, "mask": M}, allow_fallback=False)
    assert np.allclose(pred, Y, atol=1e-6)
    assert clim.last_lookup_report["active_fallback_entries"] == 0

    # Save/load round-trip
    with tempfile.TemporaryDirectory() as tmpdir:
        p = os.path.join(tmpdir, "test_clim.npz")
        sha = clim.save(p)
        assert len(sha) == 64
        clim2 = CorrectedSpatialClimatology.load(p)
        pred2 = clim2.predict({"lat": test_lats, "lon": test_lons, "mask": M}, allow_fallback=False)
        assert np.allclose(pred2, Y, atol=1e-6)

        # Missing coordinate MUST raise KeyError when allow_fallback=False
        miss_eval = {"lat": np.array([20.25]), "lon": np.array([70.25]), "mask": np.ones((1, GRID_D), dtype=bool)}
        with pytest.raises(KeyError):
            clim2.predict(miss_eval, allow_fallback=False)

        # Missing coordinate with allow_fallback=True MUST record explicit fallback count
        fb_pred = clim2.predict(miss_eval, allow_fallback=True)
        assert np.allclose(fb_pred[0], clim2.global_depth_clim, atol=1e-6)
        assert clim2.last_lookup_report["active_fallback_columns"] == 1
        assert clim2.last_lookup_report["active_fallback_entries"] == GRID_D

    # Leakage guard: time_idx > 252 must raise ValueError
    bad_train = dict(train_data)
    bad_train["time_idx"] = np.array([0, 10, 253, 0, 0, 0], dtype=np.int32)
    with pytest.raises(ValueError):
        CorrectedSpatialClimatology(max_allowed_train_day=252).fit_from_training_split(bad_train)


def test_canonical_basin_masks_mutually_exclusive_and_exhaustive():
    geo = _load_geo_ocean_mask()
    as_oc, bob_oc, summary = get_canonical_grid_basin_masks(geo)
    assert summary["grid_overlap_cells"] == 0
    assert summary["grid_unassigned_cells"] == 0
    assert summary["ocean_overlap_cells"] == 0
    assert summary["ocean_unassigned_cells"] == 0
    assert summary["ocean_arabian_sea_cells"] + summary["ocean_bay_of_bengal_cells"] == 12038

    # Boundary test right on 77.50 E
    a, b = get_basin_masks(np.array([10.0, 10.0, 10.0]), np.array([77.25, 77.50, 77.75]))
    assert list(a) == [True, True, False]
    assert list(b) == [False, False, True]
