"""
scripts/download_2019_dataset.py
Automated acquisition orchestrator for Year 2019 out-of-year generalization:
- Ingests all 6 authentic observational and target streams:
    1. OSTIA Sea Surface Temperature (UK Met Office / Copernicus)
    2. Copernicus Multi-Observation Sea Surface Salinity
    3. DUACS Sea Surface Height / Sea Level Anomaly
    4. OSCAR Surface Currents (U, V) via NASA PO.DAAC
    5. CCMP 6-Hourly Winds (U, V) via NASA PO.DAAC / RemSS
    6. GLORYS12V1 Potential Temperature Targets (Copernicus Marine)
    7. ARGO In-Situ Float Profiles (IFREMER ERDDAP)
- Supports Evaluation A (2019-01-01 to 2019-09-09) and Evaluation B (2019-01-01 to 2019-12-31)
- Tracks all files in data/manifests/2019/download_manifest_2019.csv and data/checksums.csv
"""

import os
import sys
import glob
import time
import argparse
import pandas as pd

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from scripts.download_ostia import download_ostia_period
from scripts.download_sss import download_sss_period
from scripts.download_duacs import download_duacs_period
from scripts.download_glorys import download_glorys_period
from scripts.download_oscar import download_oscar_period
from scripts.download_ccmp import download_ccmp_period
from scripts.download_argo import download_argo_profiles
from scripts.estimate_sizes import check_free_disk
from scripts.preflight_and_pilot_gate import run_preflight_checks

def acquire_2019_data(start_date="2019-01-01", end_date="2019-09-09", bbox=(5.0, 30.0, 45.0, 105.0)):
    print("=" * 80)
    print(f"ACQUIRING YEAR 2019 OBSERVATIONAL & TARGET DATA: {start_date} to {end_date}")
    print("=" * 80)

    check_free_disk(20.0)
    run_preflight_checks()

    results = {}
    t_start = time.time()

    # 1. OSTIA SST
    print("\n[1/6] OSTIA Sea Surface Temperature (SST)...")
    t0 = time.time()
    try:
        results["ostia"] = download_ostia_period(start_date, end_date, bbox=bbox)
        print(f"  OSTIA complete ({len(results['ostia'])} chunks) in {time.time() - t0:.1f}s")
    except Exception as e:
        results["ostia"] = f"FAILED: {e}"
        print(f"  OSTIA failed: {e}")

    # 2. SSS
    print("\n[2/6] Copernicus Multi-Observation Sea Surface Salinity (SSS)...")
    t0 = time.time()
    try:
        results["sss"] = download_sss_period(start_date, end_date, bbox=bbox)
        print(f"  SSS complete ({len(results['sss'])} chunks) in {time.time() - t0:.1f}s")
    except Exception as e:
        results["sss"] = f"FAILED: {e}"
        print(f"  SSS failed: {e}")

    # 3. DUACS SSH
    print("\n[3/6] DUACS Sea Level Anomaly (SSH/SLA)...")
    t0 = time.time()
    try:
        results["duacs"] = download_duacs_period(start_date, end_date, bbox=bbox)
        print(f"  DUACS complete ({len(results['duacs'])} chunks) in {time.time() - t0:.1f}s")
    except Exception as e:
        results["duacs"] = f"FAILED: {e}"
        print(f"  DUACS failed: {e}")

    # 4. GLORYS Targets
    print("\n[4/6] GLORYS12V1 Subsurface Temperature Targets (thetao)...")
    t0 = time.time()
    try:
        results["glorys"] = download_glorys_period(start_date, end_date, bbox=bbox)
        print(f"  GLORYS complete ({len(results['glorys'])} chunks) in {time.time() - t0:.1f}s")
    except Exception as e:
        results["glorys"] = f"FAILED: {e}"
        print(f"  GLORYS failed: {e}")

    # 5. CCMP Winds
    print("\n[5/6] CCMP Surface Winds (uwnd, vwnd)...")
    t0 = time.time()
    try:
        results["ccmp"] = download_ccmp_period(start_date, end_date, bbox=bbox, max_workers=6)
        print(f"  CCMP complete ({len(results['ccmp'])} daily files) in {time.time() - t0:.1f}s")
    except Exception as e:
        results["ccmp"] = f"FAILED: {e}"
        print(f"  CCMP failed: {e}")

    # 6. OSCAR Currents
    print("\n[6/6] OSCAR Surface Currents (u, v)...")
    t0 = time.time()
    try:
        results["oscar"] = download_oscar_period(start_date, end_date, bbox=bbox)
        print(f"  OSCAR complete ({len(results['oscar'])} files) in {time.time() - t0:.1f}s")
    except Exception as e:
        results["oscar"] = f"FAILED: {e}"
        print(f"  OSCAR failed: {e}")

    # 7. ARGO In-Situ Profiles
    print("\n[7/7] ARGO In-Situ Reference Profiles...")
    t0 = time.time()
    try:
        results["argo"] = download_argo_profiles(start_date, end_date, bbox=bbox)
        print(f"  ARGO complete in {time.time() - t0:.1f}s: {results['argo']}")
    except Exception as e:
        results["argo"] = f"FAILED: {e}"
        print(f"  ARGO failed: {e}")

    total_time = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"ACQUISITION RUN COMPLETE IN {total_time:.1f}s ({total_time / 60:.1f} min)")
    print("=" * 80)
    for k, v in results.items():
        st = "SUCCESS" if not isinstance(v, str) or not v.startswith("FAILED") else "FAILED"
        print(f"  {k.upper():10s}: {st}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2019 Dataset Acquisition Orchestrator")
    parser.add_argument("--full-year", action="store_true", help="Acquire full year (2019-01-01 to 2019-12-31)")
    parser.add_argument("--start-date", type=str, default="2019-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default="2019-09-09", help="End date (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.full_year:
        start_date = "2019-01-01"
        end_date = "2019-12-31"
    else:
        start_date = args.start_date
        end_date = args.end_date

    acquire_2019_data(start_date, end_date)
