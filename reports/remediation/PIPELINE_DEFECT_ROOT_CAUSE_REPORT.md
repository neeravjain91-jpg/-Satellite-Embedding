# Pipeline Defect Root-Cause Report (Phase 1 Remediation)

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Remediation Branch:** `research/pipeline-remediation`  
**Base Adversarial Review Commit:** `5744bde7ae829d3b5e4849408124468ded0b1de4`  
**Machine-Readable Audit Artifact:** [`results/remediation/climatology_integrity_audit.json`](../../results/remediation/climatology_integrity_audit.json)  
**Corrected Climatology Artifact:** [`results/remediation/climatology/corrected_training_climatology.npz`](../../results/remediation/climatology/corrected_training_climatology.npz) (`SHA-256: 10007b5360646b9586d432c3a39a5856b4989da47d6fdbd096862cbf8c24afed`)

---

## 1. Executive Summary of the Root-Cause Defect

Independent adversarial peer review (`CRIT-01`) identified a silent two-line coordinate-packing bug in `models/baselines.py` (`B1_Climatology`, lines 221 and 238–239) coupled with an unguarded silent-fallback dictionary lookup in `scripts/train_b9_residual.py` (lines 98–104). When `results/exploratory/b9_train_climatology.npz` (`SHA-256: 8233d682...80268f2`, preserved untouched) was serialized for out-of-year evaluation, **100% of fractional-latitude rows** (`lat % 1.0 ∈ {0.25, 0.50, 0.75}`, i.e. 75 of 101 grid rows; **8,591 of 11,350 active training ocean columns = 75.69%**, or **8,950 of 12,038 geographic ocean cells = 74.35%**) missed the lookup and were silently overwritten with the spatially constant domain-mean vertical profile `global_depth_clim`.

---

## 2. Exact Technical Mechanism & Independent Reproduction

### Defective Code Path (Preserved Untouched in Historical Pipeline)
In `models/baselines.py`:
```python
# Line 221: float arithmetic packing
coord_keys = np.round(lats, 2) * 1000.0 + np.round(lons, 2)
...
# Lines 238-239: floor division & modulo decoding
lat_val = round(float(u_key // 1000.0 * 1.0), 2)
lon_val = round(float(u_key % 1000.0), 2)
self.spatial_clim_map[(lat_val, lon_val)] = clim_profiles[u_idx]
```
For any fractional latitude on the canonical $0.25^\circ$ grid (e.g., $\text{lat} = 5.25^\circ\text{N}$, $\text{lon} = 48.75^\circ\text{E}$):
- `u_key = 5.25 * 1000.0 + 48.75 = 5298.75`
- `u_key // 1000.0 = 5.0` (fractional latitude truncated!)
- `u_key % 1000.0 = 298.75` (corrupted longitude shifted by $+250^\circ$, $+500^\circ$, or $+750^\circ$!)

Independent reproduction via `scripts/remediation_phase1_climatology.py` verified:
- Total spatial keys in `b1_legacy.spatial_clim_map`: **11,350**.
- Keys with corrupted longitude $> 105^\circ\text{E}$: **8,591** (`75.69%`; sample stored keys: `(5.0, 298.75)`, `(5.0, 299.0)`, ..., `(29.0, 854.75)`).
- **Why 2020 in-year runs appeared clean:** Inside `B1_Climatology.predict()`, lines 248–255 executed the *exact same* floor-division/modulo decoding. Because domain longitude width ($105^\circ - 45^\circ = 60^\circ$) is strictly smaller than the $+250^\circ$ shift increment, the corrupted keys happened to be **bijectively collision-free in memory**, yielding `max|B1_legacy.predict - Corrected| = 0.000e+00 °C` across all valid targets in 2020 Train, 2020 Val, and 2020 Test!
- **Why 2019, 2021, and ARGO out-of-year evaluations collapsed:** `scripts/train_b9_residual.py` lines 98–104 queried `b1_model.spatial_clim_map` using **true `(lat, lon)` tuples** `(5.25, 48.75)` and silently fell back to `b1_model.global_depth_clim` on every miss. Consequently, 74.35% of geographic ocean cells in `b9_train_climatology.npz` were replaced by a flat domain-mean temperature profile, producing severe spatial corruption across all 15 canonical depths:

| Depth (m) | Valid Ocean Cells | Old `.npz` vs. Corrected RMSE (°C) | MAE (°C) | Max Abs Error (°C) |
| :---: | :---: | :---: | :---: | :---: |
| 0.0 | 12,038 | 0.8520 | 0.6103 | 4.7298 |
| 5.0 | 12,038 | 0.8648 | 0.6155 | 4.9666 |
| 10.0 | 11,695 | 0.8614 | 0.6105 | 5.1576 |
| 20.0 | 11,417 | 0.9607 | 0.6646 | 5.6999 |
| 30.0 | 11,089 | 1.1124 | 0.7638 | 6.3467 |
| 50.0 | 10,614 | 1.3001 | 0.9152 | 7.7428 |
| 75.0 | 10,190 | 1.3261 | 0.9556 | 4.4798 |
| 100.0 | 9,929 | 1.4474 | 1.0550 | 3.7377 |
| 125.0 | 9,874 | 1.5099 | 1.1632 | 3.7529 |
| 150.0 | 9,813 | 1.5022 | 1.1832 | 3.9400 |
| 200.0 | 9,723 | 1.4379 | 1.1002 | 5.4320 |
| 300.0 | 9,640 | 1.3067 | 0.9596 | 4.7151 |
| 500.0 | 9,480 | 1.0531 | 0.7898 | 4.5723 |
| 700.0 | 9,363 | 1.0259 | 0.7697 | 4.5831 |
| 1,000.0 | 9,140 | 0.8546 | 0.6390 | 3.5313 |

---

## 3. Remediation Implementation & Verification

We implemented a clean, index-based grid climatology module in [`preprocessing/remediation_grid_climatology.py`](../../preprocessing/remediation_grid_climatology.py) and canonical mutually exclusive basin masks in [`preprocessing/remediation_basins.py`](../../preprocessing/remediation_basins.py):

1. **Zero Float Packing:** Coordinates map strictly to canonical integer grid indices `(lat_idx, lon_idx)` and flattened grid IDs via `np.ravel_multi_index((lat_idx, lon_idx), dims=(101, 241))` with exact inverse `np.unravel_index`.
2. **Zero Silent Fallbacks:** `lookup_by_indices(..., allow_fallback=False)` raises `KeyError` on any missing active `(cell, depth)` entry; when `allow_fallback=True` is explicitly requested, every fallback is counted and logged in `last_lookup_report`.
3. **Complete 12,038-Cell Training Coverage:** Computing the Days 0–252 GLORYS `thetao` training mean directly across all 12,038 geographic ocean cells (`fit_from_training_target_grid`) guarantees exact local 2020 training-period climatology even for 1 coastal cell that appeared surface-valid in 2019 Eval A (`151,280` active cell-depth pairs) while remaining strictly inside 2020 Days 0–252 (zero leakage from Validation, Test, 2019, or 2021).
4. **Automated `pytest` Verification (`tests/test_remediation_climatology.py`):** **7 / 7 unit tests PASSED** covering integer latitudes, all 75 fractional latitudes, integer & fractional longitudes, domain boundaries, all 24,341 canonical grid cells and all 12,038 geographic ocean cells, `.npz` save/load round-trip, explicit missing-coordinate `KeyError` & fallback counting, leakage rejection (`time_idx > 252`), and mutually exclusive exhaustive `77.5°E` basin masks (`7,267` Arabian Sea + `4,771` Bay of Bengal = `12,038` ocean cells, `0` overlap, `0` unassigned).
5. **Horizon Coverage Verification:**
   - 2020 Train / Val / Test: **0 active fallbacks** (`max|diff| = 0.000e+00 °C` vs. legacy in-memory `B1.predict()`).
   - 2019 Eval A (`151,280` active cell-depth pairs): **0 missing entries, 0 fallbacks**.
   - 2021 Eval A (`151,278` active cell-depth pairs): **0 missing entries, 0 fallbacks**.
   - 2021 Full Year (`151,278` active cell-depth pairs): **0 missing entries, 0 fallbacks**.
