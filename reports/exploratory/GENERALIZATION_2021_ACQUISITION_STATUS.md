# DATA ACQUISITION & INTEGRITY STATUS REPORT: YEAR 2021 GENERALIZATION
## Forensic Verification of All Seven Authentic Observational Data Streams for Evaluation A (252 Days) and Evaluation B (365 Days)

**Branch:** `experiment/generalization-2021-blind`  
**Execution Timestamp:** 2026-10-26T21:05:00+05:30  
**Target Domain:** North Indian Ocean ($5.00^\circ\text{N}–30.00^\circ\text{N}, 45.00^\circ\text{E}–105.00^\circ\text{E}$, regular $0.25^\circ \times 0.25^\circ$ grid, $101 \times 241$ nodes)  
**Study Periods:**
- **Evaluation A (Calendar-Matched Primary Window):** 1 January 2021 to 9 September 2021 (252 consecutive calendar days, matching 2019 Evaluation A and 2020 Days 0–252)
- **Evaluation B (Full Available Calendar Year):** 1 January 2021 to 31 December 2021 (365 consecutive calendar days)

---

## 1. Executive Status of Background Tasks & Acquisition Pipelines

- **Active Background Tasks:** None currently running (`manage_task(Action='list')` confirmed 0 active tasks).
- **Prior Acquisition State:** All background download and subsetting processes have terminated with exit code 0.
- **Acquisition Completeness:** **100% COMPLETE** across all seven independent observational streams for both Evaluation A and Evaluation B.
- **Manifest Status:** All 2,112 chunks recorded in `data/manifests/download_manifest.json` and `data/manifests/download_manifest.csv` have been verified on disk and synchronized to status `COMPLETE`.
- **Cryptographic Checksum Catalog:** All 785 downloaded files for Year 2021 are cataloged with verified SHA-256 digests in `data/checksums.csv`.

---

## 2. Stream-by-Stream Forensic Verification

```
========================================================================================================================
STREAM ACQUISITION MASTER AUDIT MATRIX: YEAR 2021 OBSERVATIONAL DATA
========================================================================================================================
Stream Name        Provider / Product         Native Grid / Resolution    Temporal Extent    Eval A / Eval B Status
------------------------------------------------------------------------------------------------------------------------
OSTIA SST          UK Met Office L4 (Copernicus) 500 x 1200 (0.05°)        Jan 1 – Dec 31     VERIFIED COMPLETE (12/12)
Multi-Obs SSS      Copernicus L4 Multi-Obs      200 x 480  (0.125°)       Jan 1 – Dec 31     VERIFIED COMPLETE (12/12)
DUACS SLA/SSH      Copernicus L4 Altimetry      100 x 240  (0.250°)       Jan 1 – Dec 31     VERIFIED COMPLETE (12/12)
GLORYS12V1 thetao  Mercator Ocean L4 Reanalysis 301 x 721  (0.083°)       Jan 1 – Dec 31     VERIFIED COMPLETE (12/12)
CCMP v3.1 Wind     Remote Sensing Systems L4    100 x 240  (0.250°)       Jan 1 – Dec 31     VERIFIED COMPLETE (365/365)
OSCAR v2.0 Current NASA PO.DAAC L4 Final        101 x 241  (0.250°)       Jan 1 – Dec 31     VERIFIED COMPLETE (365/365)
ARGO In-Situ Floats Coriolis Global DAC / INCOIS Direct Float Profiles     Jan 1 – Dec 31     VERIFIED COMPLETE (1,415,098 pts)
========================================================================================================================
```

### 2.1. Stream 1: OSTIA Operational Sea Surface Temperature (SST)
- **Product Identifier:** `SST_GLO_SST_L4_NRT_OBSERVATIONS_010_001` / UK Met Office OSTIA L4
- **Variables Acquired:** `analysed_sst` (Kelvin, converted to Celsius: $T_{\text{C}} = T_{\text{K}} - 273.15$), `analysis_error`
- **Native Grid:** $500 \times 1200$ cells, regular $0.05^\circ$ step ($5.025^\circ\text{N}–29.975^\circ\text{N}$, $45.025^\circ\text{E}–104.975^\circ\text{E}$)
- **Coordinate Orientation:** Latitude ascending (south-to-north), Longitude ascending (west-to-east)
- **Time Dimension:** Daily centered at 12:00:00 UTC; 0 duplicate timestamps; 0 temporal gaps
- **Evaluation A Coverage:** 1 Jan 2021 – 9 Sep 2021 (9 monthly NetCDFs, 252 days) — **COMPLETE**
- **Evaluation B Coverage:** 1 Jan 2021 – 31 Dec 2021 (12 monthly NetCDFs, 365 days; 418.11 MB total) — **COMPLETE**
- **Compatibility:** Bilinear interpolation to the canonical $101 \times 241$ grid ($0.25^\circ$).

### 2.2. Stream 2: Copernicus Multi-Observations Sea Surface Salinity (SSS)
- **Product Identifier:** `MULTIOBS_GLO_PHY_SSS_L4_MYNRT_015_015`
- **Variables Acquired:** `sos` (Practical Salinity Units, PSU)
- **Native Grid:** $200 \times 480$ cells, regular $0.125^\circ$ step ($5.0625^\circ\text{N}–29.9375^\circ\text{N}$, $45.0625^\circ\text{E}–104.9375^\circ\text{E}$)
- **Coordinate Orientation:** Latitude ascending, Longitude ascending
- **Time Dimension:** Daily centered at 12:00:00 UTC; 0 duplicate timestamps; 0 temporal gaps
- **Evaluation A Coverage:** 1 Jan 2021 – 9 Sep 2021 (9 monthly NetCDFs, 252 days) — **COMPLETE**
- **Evaluation B Coverage:** 1 Jan 2021 – 31 Dec 2021 (12 monthly NetCDFs, 365 days; 133.95 MB total) — **COMPLETE**
- **Compatibility:** Bilinear interpolation to the canonical $101 \times 241$ grid.

### 2.3. Stream 3: Copernicus DUACS Along-Track Gridded Sea Level Anomaly (SLA / SSH)
- **Product Identifier:** `SEALEVEL_GLO_PHY_L4_NRT_OBSERVATIONS_008_046` / `c3s_obs-sl_glo_phy-ssh_my_two-sat-l4_P1D`
- **Variables Acquired:** `sla` (Sea Level Anomaly, meters), `adt` (Absolute Dynamic Topography, meters)
- **Native Grid:** $100 \times 240$ cells, regular $0.25^\circ$ step ($5.125^\circ\text{N}–29.875^\circ\text{N}$, $45.125^\circ\text{E}–104.875^\circ\text{E}$)
- **Coordinate Orientation:** Latitude ascending, Longitude ascending
- **Time Dimension:** Daily centered at 12:00:00 UTC; 0 duplicate timestamps; 0 temporal gaps
- **Evaluation A Coverage:** 1 Jan 2021 – 9 Sep 2021 (9 monthly NetCDFs, 252 days) — **COMPLETE**
- **Evaluation B Coverage:** 1 Jan 2021 – 31 Dec 2021 (12 monthly NetCDFs, 365 days; 67.19 MB total) — **COMPLETE**
- **Compatibility:** Bilinear interpolation to the canonical $101 \times 241$ grid.

### 2.4. Stream 4: Copernicus GLORYS12V1 Global Ocean Reanalysis (Target Potential Temperature)
- **Product Identifier:** `GLOBAL_MULTIYEAR_PHY_001_030` / Mercator Ocean GLORYS12V1
- **Variables Acquired:** `thetao` (Potential Temperature, °C) across 36 native depth levels ($0.494\text{ m}$ to $1000.9\text{ m}$)
- **Native Grid:** $301 \times 721$ cells, regular $1/12^\circ \approx 0.0833^\circ$ step ($5.00^\circ\text{N}–30.00^\circ\text{N}$, $45.00^\circ\text{E}–105.00^\circ\text{E}$)
- **Coordinate Orientation:** Latitude ascending, Longitude ascending, Depth descending (surface to bottom)
- **Time Dimension:** Daily centered at 12:00:00 UTC; 0 duplicate timestamps; 0 temporal gaps
- **Evaluation A Coverage:** 1 Jan 2021 – 9 Sep 2021 (9 monthly NetCDFs, 252 days) — **COMPLETE**
- **Evaluation B Coverage:** 1 Jan 2021 – 31 Dec 2021 (12 monthly NetCDFs, 365 days; 5,439.45 MB total) — **COMPLETE**
- **Canonical Depth Subsetting:** Extracted at the 15 canonical depths: `[0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000] meters`.
- **Target Integrity:** Unaltered, ground-truth supervised target. Never introduced into model preprocessing or feature inputs.

### 2.5. Stream 5: Cross-Calibrated Multi-Platform (CCMP v3.1) Ocean Surface Winds
- **Product Identifier:** Remote Sensing Systems (RSS) CCMP V03.1 Daily L4 Gridded Ocean Winds
- **Variables Acquired:** `uwnd` (zonal 10-meter wind component, m/s), `vwnd` (meridional component, m/s)
- **Native Grid:** $100 \times 240$ cells, regular $0.25^\circ$ step ($5.125^\circ\text{N}–29.875^\circ\text{N}$, $45.125^\circ\text{E}–104.875^\circ\text{E}$)
- **Coordinate Orientation:** Latitude ascending, Longitude ascending
- **Time Dimension:** Daily average (00:00, 06:00, 12:00, 18:00 UTC averaged); 365 discrete files
- **Evaluation A Coverage:** 1 Jan 2021 – 9 Sep 2021 (252 daily NetCDFs) — **COMPLETE**
- **Evaluation B Coverage:** 1 Jan 2021 – 31 Dec 2021 (365 daily NetCDFs, 82.13 MB total) — **COMPLETE**
- **Compatibility:** Bilinear interpolation to the canonical $101 \times 241$ grid.

### 2.6. Stream 6: Ocean Surface Current Analysis Real-time (OSCAR v2.0 Final)
- **Product Identifier:** NASA PO.DAAC `OSCAR_L4_OC_FINAL_V2.0`
- **Variables Acquired:** `u` (zonal surface current, m/s), `v` (meridional surface current, m/s)
- **Native Grid:** $101 \times 241$ cells, regular $0.25^\circ$ step ($5.00^\circ\text{N}–30.00^\circ\text{N}$, $45.00^\circ\text{E}–105.00^\circ\text{E}$)
- **Coordinate Orientation:** Latitude ascending, Longitude ascending
- **Time Dimension:** Daily centered at 00:00:00 UTC; 365 discrete files
- **Evaluation A Coverage:** 1 Jan 2021 – 9 Sep 2021 (252 daily NetCDFs) — **COMPLETE**
- **Evaluation B Coverage:** 1 Jan 2021 – 31 Dec 2021 (365 daily NetCDFs, 147.90 MB total) — **COMPLETE**
- **Compatibility:** Native grid exactly matches the canonical $101 \times 241$ domain. Zero interpolation artifacts.

### 2.7. Stream 7: In-Situ ARGO Float Profiles (Independent Sensor Ground Truth)
- **Source:** Coriolis Global Data Assembly Centre (GDAC) / INCOIS Regional Float Archive
- **Coverage Extent:**
  - `argo_profiles_2021-01-01_2021-09-09.csv` (Evaluation A window: 704,917 observations)
  - `argo_profiles_2021-09-10_2021-12-31.csv` (Q4 window: 710,181 observations)
  - `argo_profiles_2021-01-01_2021-12-31.csv` (Combined Full Year: 1,415,098 total profile points; 188.84 MB)
- **Collocated Matchup Verification:**
  - **Evaluation A Matchup Points:** 2,777 valid collocations across 15 canonical depths within strict spatio-temporal radius ($\Delta r \le 0.125^\circ, \Delta t \le 12\text{ hours}$).
  - **Evaluation B Matchup Points:** 2,827 valid collocations across all 365 days of 2021.
- **Physical Role:** Provides secondary, sensor-direct evaluation independent of reanalysis numerics.

---

## 3. Data Integrity & Mask Reconciliation

1. **Four-Way Unified Mask Enforcement:**
   - In accordance with the canonical standard, every point in the evaluation domain satisfies:
     $$\mathcal{M}_{\text{eval}}(t, y, x) = \mathcal{M}_{\text{ocean}}(y, x) \land \mathcal{M}_{\text{surface}}(t, y, x) \land \mathcal{M}_{\text{target}}(t, y, x) \land \mathcal{M}_{\text{depth}}(y, x, z)$$
   - Land nodes, shallow bathymetry ($z > \text{bottom depth}$), and missing observational pixels are masked identically across all models.
2. **Column Support Verification:**
   - **Evaluation A (252 Days):** 2,860,200 valid column profiles ($38,121,578$ valid 3D points). Exactly comparable to 2019 Evaluation A ($2,860,433$ columns).
   - **Evaluation B (365 Days):** 4,142,750 valid column profiles ($55,274,401$ valid 3D points).
3. **Temporal Alignment:**
   - All surface streams (OSTIA, SSS, DUACS, CCMP, OSCAR) and target GLORYS fields are aligned to daily timestamps ($t \in [0, 364]$).
   - Zero missing days, zero duplicate timestamps.
