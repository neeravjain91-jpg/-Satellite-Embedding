"""
scripts/download_oscar_robust.py
Robust parallel OSCAR acquisition:
- Uses 3 workers with retry backoff and explicit timeouts.
- Direct HTTPS streaming from PO.DAAC Cumulus with .netrc authentication.
- Automatically handles Windows file cleanup and schema-aware subsetting.
"""

import os
import sys
import time
import requests
import pandas as pd
import xarray as xr
import concurrent.futures

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from scripts.manifest_manager import ManifestManager
from scripts.download_oscar import subset_oscar_dataset, COLLECTION_SHORTNAME, ensure_earthdata_netrc

PO_DAAC_BASE = "https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-protected/OSCAR_L4_OC_FINAL_V2.0"


def fetch_and_subset_day(date_str, output_dir="data/raw/oscar", bbox=(5.0, 30.0, 45.0, 105.0)):
    out_file = os.path.join(output_dir, f"oscar_{date_str}.nc")
    if os.path.exists(out_file) and os.path.getsize(out_file) > 100000:
        return date_str, out_file

    date_compact = date_str.replace("-", "")
    url = f"{PO_DAAC_BASE}/oscar_currents_final_{date_compact}.nc"
    tmp_file = os.path.join(output_dir, f"_dl_{date_compact}.nc")

    last_err = None
    for attempt in range(1, 5):
        try:
            t0 = time.time()
            with requests.Session() as s:
                with s.get(url, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    with open(tmp_file, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)

            # Subset using xarray
            with xr.open_dataset(tmp_file) as ds:
                sub = subset_oscar_dataset(ds, bbox=bbox)
                sub.to_netcdf(out_file)

            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except Exception:
                    pass

            if os.path.exists(out_file) and os.path.getsize(out_file) > 100000:
                dt_elapsed = time.time() - t0
                print(f"[OK] {date_str} saved in {dt_elapsed:.1f}s ({os.path.getsize(out_file)/1024:.1f} KB)")
                return date_str, out_file
            else:
                raise RuntimeError(f"Output file {out_file} was empty or too small.")

        except Exception as e:
            last_err = e
            if os.path.exists(tmp_file):
                try:
                    os.remove(tmp_file)
                except Exception:
                    pass
            time.sleep(1.5 * attempt)

    print(f"[FAIL] {date_str} failed after 4 attempts: {last_err}")
    return date_str, None


def run_acquisition(start_date="2019-01-01", end_date="2019-09-09", max_workers=3):
    auth_ok, auth_msg = ensure_earthdata_netrc()
    if not auth_ok:
        raise PermissionError(f"Credentials missing: {auth_msg}")

    date_range = [d.strftime("%Y-%m-%d") for d in pd.date_range(start_date, end_date)]
    missing = [d for d in date_range if not os.path.exists(f"data/raw/oscar/oscar_{d}.nc") or os.path.getsize(f"data/raw/oscar/oscar_{d}.nc") < 100000]
    print(f"Total required dates: {len(date_range)} | Missing dates: {len(missing)}")

    if not missing:
        print("All dates already downloaded!")
        return

    print(f"Starting acquisition of {len(missing)} dates with {max_workers} parallel workers...")
    completed = []
    failed = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_and_subset_day, d): d for d in missing}
        for f in concurrent.futures.as_completed(futures):
            d, out = f.result()
            if out:
                completed.append((d, out))
            else:
                failed.append(d)

    if failed:
        print(f"\nRetrying {len(failed)} failed dates sequentially...")
        for d in failed:
            _, out = fetch_and_subset_day(d)
            if out:
                completed.append((d, out))

    # Sequential manifest registration
    print("\nUpdating manifest and checksums...")
    mgr = ManifestManager()
    for d, out in completed:
        mgr.record_chunk(
            dataset="OSCAR",
            dataset_id=COLLECTION_SHORTNAME,
            variable="u_v",
            start_datetime=d,
            end_datetime=d,
            bbox=(5.0, 30.0, 45.0, 105.0),
            depth_range=(0, 0),
            output_file=out,
            status="COMPLETE"
        )

    remaining = [d for d in date_range if not os.path.exists(f"data/raw/oscar/oscar_{d}.nc")]
    print(f"Acquisition complete! Remaining missing: {len(remaining)}")


if __name__ == "__main__":
    run_acquisition()
