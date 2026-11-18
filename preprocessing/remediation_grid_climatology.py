"""
preprocessing/remediation_grid_climatology.py

Robust integer-grid-index spatial-depth climatology replacing the defective
floating-point coordinate packing (lat*1000 + lon with //1000 and %1000) in
models/baselines.py (B1_Climatology) and scripts/train_b9_residual.py.

Design invariants:
1. Canonical coordinates map to exact integer indices (lat_idx, lon_idx) and
   flattened grid IDs via np.ravel_multi_index((lat_idx, lon_idx), (H, W)).
2. Exact round-trip decoding via np.unravel_index(flat_id, (H, W)) recovers the
   original (lat, lon) coordinate for all 24,341 canonical grid cells.
3. No silent fallback to global_depth_clim is permitted. Every lookup tracks
   fallback usage explicitly; by default (allow_fallback=False) any lookup miss
   raises KeyError.
4. Training-only chronology is enforced: fit_from_training_split verifies that
   all supplied time indices fall strictly within permissible training days
   (Days 0..252 of 2020).
"""

import os
import json
import hashlib
import numpy as np

from preprocessing.canonical_grid import (
    CANONICAL_LATS,
    CANONICAL_LONS,
    CANONICAL_DEPTHS,
)

GRID_RESOLUTION = float(CANONICAL_LATS[1] - CANONICAL_LATS[0])  # 0.25 deg

GRID_H = len(CANONICAL_LATS)   # 101
GRID_W = len(CANONICAL_LONS)   # 241
GRID_D = len(CANONICAL_DEPTHS) # 15
COORD_TOL = 1e-4               # degrees tolerance for exact grid coordinate matching


def coords_to_grid_indices(lats, lons, strict=True):
    """
    Maps latitude/longitude arrays to canonical integer indices (lat_idx, lon_idx)
    and canonical flattened grid identifiers via np.ravel_multi_index.

    If strict=True, raises ValueError if any coordinate deviates from a canonical
    0.25 deg grid node by more than COORD_TOL or falls outside domain bounds.
    """
    lats_arr = np.asarray(lats, dtype=np.float64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    if lats_arr.shape != lons_arr.shape:
        raise ValueError(f"Shape mismatch: lats {lats_arr.shape} vs lons {lons_arr.shape}")

    lat_f = (lats_arr - float(CANONICAL_LATS[0])) / float(GRID_RESOLUTION)
    lon_f = (lons_arr - float(CANONICAL_LONS[0])) / float(GRID_RESOLUTION)

    lat_idx = np.rint(lat_f).astype(np.int64)
    lon_idx = np.rint(lon_f).astype(np.int64)

    in_bounds = (
        (lat_idx >= 0) & (lat_idx < GRID_H) &
        (lon_idx >= 0) & (lon_idx < GRID_W)
    )
    if strict:
        if not np.all(in_bounds):
            bad = np.where(~in_bounds)[0][:5]
            samples = [(float(lats_arr.flat[i]), float(lons_arr.flat[i])) for i in bad]
            raise ValueError(f"Coordinates outside canonical grid bounds: {samples}")
        lat_err = np.abs(CANONICAL_LATS[lat_idx] - lats_arr)
        lon_err = np.abs(CANONICAL_LONS[lon_idx] - lons_arr)
        if np.any(lat_err > COORD_TOL) or np.any(lon_err > COORD_TOL):
            max_e = float(max(np.max(lat_err), np.max(lon_err)))
            raise ValueError(
                f"Off-grid coordinate detected (max deviation {max_e:.6f} deg > {COORD_TOL} deg)."
            )
    else:
        lat_idx = np.clip(lat_idx, 0, GRID_H - 1)
        lon_idx = np.clip(lon_idx, 0, GRID_W - 1)

    flat_idx = np.ravel_multi_index((lat_idx, lon_idx), dims=(GRID_H, GRID_W))
    return lat_idx, lon_idx, flat_idx


def grid_indices_to_coords(flat_idx):
    """
    Decodes canonical flattened grid identifiers back to exact (lat_idx, lon_idx, lat, lon).
    """
    flat_arr = np.asarray(flat_idx, dtype=np.int64)
    lat_idx, lon_idx = np.unravel_index(flat_arr, shape=(GRID_H, GRID_W))
    return lat_idx, lon_idx, CANONICAL_LATS[lat_idx], CANONICAL_LONS[lon_idx]


class CorrectedSpatialClimatology:
    """
    Index-based training-only spatial-depth climatology T_clim(lat_idx, lon_idx, depth).
    Eliminates float-key hashing and prevents silent fallback to global_depth_clim.
    """

    def __init__(self, max_allowed_train_day=252):
        self.max_allowed_train_day = int(max_allowed_train_day)
        self.grid_clim_3d = None            # [101, 241, 15] float32 (NaN where no training target)
        self.valid_depth_mask = None        # [101, 241, 15] bool (True where >=1 valid train obs)
        self.valid_cell_mask = None         # [101, 241] bool (True where >=1 depth has train obs)
        self.train_counts_3d = None         # [101, 241, 15] int32
        self.global_depth_clim = None       # [15] float32 (diagnostic reference only; never silently used)
        self.train_days_observed = None
        self.n_train_columns = 0
        self.last_lookup_report = None
        self.is_fitted = False

    def fit_from_training_split(self, train_data, expected_geo_ocean_mask=None):
        """
        Fits spatial-depth mean strictly on permissible 2020 training split.
        Asserts zero leakage from validation/test days (time_idx <= max_allowed_train_day).
        """
        time_idx = np.asarray(train_data["time_idx"], dtype=np.int64)
        if np.any(time_idx < 0) or np.any(time_idx > self.max_allowed_train_day):
            raise ValueError(
                f"Chronology violation: time_idx range [{time_idx.min()}, {time_idx.max()}] "
                f"exceeds training limit [0, {self.max_allowed_train_day}]."
            )

        Y = np.asarray(train_data["Y"], dtype=np.float64)       # [N, 15]
        M = np.asarray(train_data["mask"], dtype=bool)          # [N, 15]
        lats = np.asarray(train_data["lat"], dtype=np.float64)
        lons = np.asarray(train_data["lon"], dtype=np.float64)

        lat_idx, lon_idx, flat_idx = coords_to_grid_indices(lats, lons, strict=True)
        n_cells = GRID_H * GRID_W

        sum_grid = np.zeros((n_cells, GRID_D), dtype=np.float64)
        cnt_grid = np.zeros((n_cells, GRID_D), dtype=np.int64)
        global_clim = np.zeros(GRID_D, dtype=np.float64)

        for d in range(GRID_D):
            valid_d = M[:, d] & np.isfinite(Y[:, d])
            if not np.any(valid_d):
                raise ValueError(f"Zero valid training targets at depth index {d}.")
            global_clim[d] = float(np.mean(Y[valid_d, d]))
            sum_grid[:, d] = np.bincount(flat_idx[valid_d], weights=Y[valid_d, d], minlength=n_cells)
            cnt_grid[:, d] = np.bincount(flat_idx[valid_d], minlength=n_cells)

        valid_depth_flat = cnt_grid > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_flat = np.where(valid_depth_flat, sum_grid / np.maximum(cnt_grid, 1), np.nan)

        self.grid_clim_3d = mean_flat.reshape((GRID_H, GRID_W, GRID_D)).astype(np.float32)
        self.valid_depth_mask = valid_depth_flat.reshape((GRID_H, GRID_W, GRID_D))
        self.valid_cell_mask = np.any(self.valid_depth_mask, axis=-1)
        self.train_counts_3d = cnt_grid.reshape((GRID_H, GRID_W, GRID_D)).astype(np.int32)
        self.global_depth_clim = global_clim.astype(np.float32)
        self.train_days_observed = [int(time_idx.min()), int(time_idx.max())]
        self.n_train_columns = int(len(lats))
        self.is_fitted = True

        if expected_geo_ocean_mask is not None:
            geo = np.asarray(expected_geo_ocean_mask, dtype=bool)
            # Every cell observed in training must be inside geo_ocean_mask
            outside = self.valid_cell_mask & (~geo)
            if np.any(outside):
                raise AssertionError(f"Found {int(outside.sum())} climatology cells outside geographic_ocean_mask.")
        return self

    def fit_from_training_target_grid(self, thetao_train, geo_ocean_mask, depth_valid_mask, train_day_indices):
        """
        Fits training-only spatial-depth mean over ALL 12,038 geographic ocean cells
        directly from 2020 Days 0..252 GLORYS thetao [T_tr, 15, 101, 241].
        Guarantees exact local 2020 training climatology even for coastal cells whose
        satellite surface stream was masked in 2020 but valid in another year (e.g., 1 cell in 2019).
        """
        t_idx = np.asarray(train_day_indices, dtype=np.int64)
        if np.any(t_idx < 0) or np.any(t_idx > self.max_allowed_train_day):
            raise ValueError(
                f"Chronology violation: train_day_indices range [{t_idx.min()}, {t_idx.max()}] "
                f"exceeds training limit [0, {self.max_allowed_train_day}]."
            )

        th = np.asarray(thetao_train, dtype=np.float64)            # [T_tr, 15, 101, 241]
        geo = np.asarray(geo_ocean_mask, dtype=bool)               # [101, 241]
        dmk = np.asarray(depth_valid_mask, dtype=bool)             # [15, 101, 241]
        valid_4d = np.isfinite(th) & dmk[None, :, :, :] & geo[None, None, :, :]

        sum_dhw = np.where(valid_4d, th, 0.0).sum(axis=0)          # [15, 101, 241]
        cnt_dhw = valid_4d.sum(axis=0)                             # [15, 101, 241]
        valid_dhw = cnt_dhw > 0

        with np.errstate(divide="ignore", invalid="ignore"):
            mean_dhw = np.where(valid_dhw, sum_dhw / np.maximum(cnt_dhw, 1), np.nan)

        global_clim = np.zeros(GRID_D, dtype=np.float64)
        for d in range(GRID_D):
            vd = valid_4d[:, d, :, :]
            global_clim[d] = float(np.mean(th[:, d, :, :][vd]))

        self.grid_clim_3d = np.transpose(mean_dhw, (1, 2, 0)).astype(np.float32)
        self.valid_depth_mask = np.transpose(valid_dhw, (1, 2, 0))
        self.valid_cell_mask = np.any(self.valid_depth_mask, axis=-1)
        self.train_counts_3d = np.transpose(cnt_dhw, (1, 2, 0)).astype(np.int32)
        self.global_depth_clim = global_clim.astype(np.float32)
        self.train_days_observed = [int(t_idx.min()), int(t_idx.max())]
        self.n_train_columns = int(geo.sum() * len(t_idx))
        self.is_fitted = True

        # Assert 100% coverage of all 12,038 geographic ocean cells
        missing_geo = geo & (~self.valid_cell_mask)
        if np.any(missing_geo):
            raise AssertionError(f"Missing {int(missing_geo.sum())} geographic ocean cells in 2020 training target grid.")
        return self

    def lookup_by_indices(self, lat_idx, lon_idx, target_mask=None, allow_fallback=False):
        """
        Looks up spatial-depth climatology [N, 15] by integer grid indices.

        - For any valid (column, depth) entry where target_mask[i, d] is True (or
          for all cells if target_mask is None), requires valid_depth_mask[li, lo, d] == True.
        - Below-seabed masked-out entries (target_mask[i, d] == False) are filled with
          global_depth_clim[d] ONLY to prevent NaN propagation in PyTorch tensors, while
          strictly recording masked_seabed_fill_count separately from active_fallback_count.
        - If an ACTIVE (valid) cell/depth misses the climatology map:
            * allow_fallback=False -> raises KeyError immediately (no silent fallback!).
            * allow_fallback=True  -> fills with global_depth_clim and records exact count
              and coordinates in self.last_lookup_report.
        """
        if not self.is_fitted:
            raise RuntimeError("CorrectedSpatialClimatology must be fitted or loaded before lookup.")

        li = np.asarray(lat_idx, dtype=np.int64)
        lo = np.asarray(lon_idx, dtype=np.int64)
        if np.any((li < 0) | (li >= GRID_H) | (lo < 0) | (lo >= GRID_W)):
            raise IndexError("Grid indices out of canonical bounds.")

        vals = self.grid_clim_3d[li, lo, :].copy()        # [N, 15]
        has_clim = self.valid_depth_mask[li, lo, :]       # [N, 15]

        if target_mask is not None:
            tmask = np.asarray(target_mask, dtype=bool)
            active_miss = tmask & (~has_clim)
            inactive_miss = (~tmask) & (~has_clim)
        else:
            # When target_mask is omitted, check column-level coverage (at least depth 0 valid)
            # and treat missing deeper levels as bathymetric NaN unless entire column is missing.
            col_has_any = self.valid_cell_mask[li, lo]
            active_miss = (~col_has_any)[:, None] & np.ones_like(has_clim, dtype=bool)
            inactive_miss = (~active_miss) & (~has_clim)

        n_active_miss = int(active_miss.sum())
        n_inactive_seabed = int(inactive_miss.sum())

        if n_active_miss > 0 and not allow_fallback:
            miss_rows = np.where(np.any(active_miss, axis=-1))[0][:5]
            sample_coords = [(float(CANONICAL_LATS[li[r]]), float(CANONICAL_LONS[lo[r]])) for r in miss_rows]
            raise KeyError(
                f"Climatology lookup missed {n_active_miss} active (cell, depth) entries "
                f"(sample coords: {sample_coords}) with allow_fallback=False."
            )

        # Fill inactive below-seabed cells (never included in masked loss or evaluation)
        if n_inactive_seabed > 0:
            vals = np.where(inactive_miss, self.global_depth_clim[None, :], vals)

        fallback_coords = []
        if n_active_miss > 0:
            vals = np.where(active_miss, self.global_depth_clim[None, :], vals)
            miss_rows = np.unique(np.where(active_miss)[0])
            fallback_coords = [
                (int(li[r]), int(lo[r]), float(CANONICAL_LATS[li[r]]), float(CANONICAL_LONS[lo[r]]))
                for r in miss_rows[:25]
            ]

        self.last_lookup_report = {
            "n_columns": int(len(li)),
            "active_fallback_entries": n_active_miss,
            "active_fallback_columns": int(np.any(active_miss, axis=-1).sum()),
            "inactive_seabed_fill_entries": n_inactive_seabed,
            "allow_fallback": bool(allow_fallback),
            "sample_active_fallback_coords": fallback_coords,
        }
        return vals.astype(np.float32)

    def predict(self, eval_data, allow_fallback=False):
        """
        Drop-in replacement for B1_Climatology.predict(eval_data) using exact
        canonical grid indices with explicit fallback accounting.
        """
        lat_idx, lon_idx, _ = coords_to_grid_indices(eval_data["lat"], eval_data["lon"], strict=True)
        tmask = eval_data.get("mask", None)
        return self.lookup_by_indices(lat_idx, lon_idx, target_mask=tmask, allow_fallback=allow_fallback)

    def save(self, npz_path):
        """Saves corrected climatology with canonical grid metadata and returns SHA-256."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted CorrectedSpatialClimatology.")
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)
        np.savez_compressed(
            npz_path,
            grid_clim_3d=self.grid_clim_3d,
            valid_depth_mask=self.valid_depth_mask,
            valid_cell_mask=self.valid_cell_mask,
            train_counts_3d=self.train_counts_3d,
            global_depth_clim=self.global_depth_clim,
            canonical_lats=CANONICAL_LATS.astype(np.float32),
            canonical_lons=CANONICAL_LONS.astype(np.float32),
            canonical_depths=CANONICAL_DEPTHS.astype(np.float32),
            train_days_range=np.array(self.train_days_observed, dtype=np.int32),
            n_train_columns=np.array([self.n_train_columns], dtype=np.int64),
        )
        h = hashlib.sha256()
        with open(npz_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @classmethod
    def load(cls, npz_path):
        """Loads persisted corrected climatology and verifies canonical grid integrity."""
        d = np.load(npz_path)
        assert np.allclose(d["canonical_lats"], CANONICAL_LATS, atol=1e-5), "Canonical latitude mismatch!"
        assert np.allclose(d["canonical_lons"], CANONICAL_LONS, atol=1e-5), "Canonical longitude mismatch!"
        assert np.allclose(d["canonical_depths"], CANONICAL_DEPTHS, atol=1e-5), "Canonical depth mismatch!"

        obj = cls(max_allowed_train_day=int(d["train_days_range"][1]))
        obj.grid_clim_3d = d["grid_clim_3d"].astype(np.float32)
        obj.valid_depth_mask = d["valid_depth_mask"].astype(bool)
        obj.valid_cell_mask = d["valid_cell_mask"].astype(bool)
        obj.train_counts_3d = d["train_counts_3d"].astype(np.int32)
        obj.global_depth_clim = d["global_depth_clim"].astype(np.float32)
        obj.train_days_observed = [int(d["train_days_range"][0]), int(d["train_days_range"][1])]
        obj.n_train_columns = int(d["n_train_columns"][0])
        obj.is_fitted = True
        return obj
