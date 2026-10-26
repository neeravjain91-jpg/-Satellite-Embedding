"""
scripts/download_oscar_fast.py
High-speed parallel acquisition for OSCAR Surface Currents:
- Product: OSCAR_L4_OC_FINAL_V2.0
- Collection: C2098858642-POCLOUD
- Directly streams from NASA PO.DAAC protected cloud archive over HTTPS with .netrc authentication.
- Automatically applies canonical 0.25° spatial subsetting [101 lat, 241 lon].
- Thread-safe architecture: worker threads perform isolated downloads and subsetting;
  provenance manifest registration occurs sequentially in the main thread.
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

from scripts.manifest_manager import ManifestManager, retry_with_backoff
from scripts.download_oscar import subset_oscar_dataset, COLLECTION_SHORTNAME, ensure_earthdata_netrc

PO_DAAC_BASE_URL = "https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-protected/OSCAR_L4_OC_FINAL_V2.0"


def download_single_oscar_file(date_str, output_dir="data/raw/oscar", bbox=(5.0, 30.0, 45.0, 105.0)):
    """Downloads one daily OSCAR granule and subsets to domain (pure isolated worker function)."""
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"oscar_{date_str}.nc")

    # If valid target already exists, skip download
    if os.path.exists(out_file) and os.path.getsize(out_file) > 100000:
        return date_str, out_file

    date_compact = date_str.replace("-", "")
    filename = f"oscar_currents_final_{date_compact}.nc"
    url = f"{PO_DAAC_BASE_URL}/{filename}"
    tmp_file = os.path.join(output_dir, f"_tmp_{date_compact}_{os.getpid()}.nc")

    def _fetch():
        with requests.Session() as s:
            with s.get(url, stream=True, timeout=(15, 60)) as r:
                if r.status_code in (401, 403):
                    raise PermissionError(f"HTTP {r.status_code} Unauthorized for {url}. Check .netrc credentials.")
                r.raise_for_status()
                with open(tmp_file, "wb") as f_out:
                    for chunk in r.iter_content(chunk_size=512 * 1024):
                        if chunk:
                            f_out.write(chunk)

    try:
        retry_with_backoff(_fetch, max_retries=5, initial_delay=2.0, backoff_factor=1.5)

        # Spatial subsetting
        with xr.open_dataset(tmp_file) as ds:
            sub = subset_oscar_dataset(ds, bbox=bbox)
            sub.to_netcdf(out_file)

        if os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except Exception:
                pass

        if os.path.exists(out_file) and os.path.getsize(out_file) > 100000:
            print(f"[COMPLETE] OSCAR {date_str} subsetted and saved ({os.path.getsize(out_file)/1024:.1f} KB)")
            return date_str, out_file
        else:
            raise RuntimeError(f"Output file {out_file} was not written properly.")

    except Exception as e:
        if os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except Exception:
                pass
        print(f"[ERROR] OSCAR download failed for {date_str}: {e}")
        raise


def download_oscar_fast(start_date="2019-01-01", end_date="2019-09-09", max_workers=6):
    """Downloads all missing OSCAR granules for the given date range using parallel workers."""
    auth_ok, auth_msg = ensure_earthdata_netrc()
    if not auth_ok:
        raise PermissionError(f"NASA Earthdata credentials missing: {auth_msg}")

    date_range = [d.strftime("%Y-%m-%d") for d in pd.date_range(start_date, end_date)]
    print(f"Checking {len(date_range)} OSCAR dates ({start_date} to {end_date})...")

    missing_dates = []
    complete_dates = []

    for d in date_range:
        out_f = os.path.join("data/raw/oscar", f"oscar_{d}.nc")
        if os.path.exists(out_f) and os.path.getsize(out_f) > 100000:
            complete_dates.append((d, out_f))
        else:
            missing_dates.append(d)

    print(f"Found {len(complete_dates)} complete dates. Downloading {len(missing_dates)} missing dates with {max_workers} workers...")

    if missing_dates:
        failed_dates = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_date = {executor.submit(download_single_oscar_file, d): d for d in missing_dates}
            for future in concurrent.futures.as_completed(future_to_date):
                d = future_to_date[future]
                try:
                    res = future.result()
                    complete_dates.append(res)
                except Exception as e:
                    print(f"[RETRY QUEUE] Deferring {d} due to error: {e}")
                    failed_dates.append(d)

        if failed_dates:
            print(f"\nRetrying {len(failed_dates)} deferred OSCAR dates sequentially...")
            for d in failed_dates:
                try:
                    res = download_single_oscar_file(d)
                    complete_dates.append(res)
                except Exception as e:
                    print(f"[FAILED] Final attempt failed for {d}: {e}")

    # Sequential Provenance Registration in Main Thread (100% thread safe)
    print("\nRegistering provenance manifest and checksums sequentially...")
    manifest_mgr = ManifestManager()
    for d, out_path in complete_dates:
        manifest_mgr.record_chunk(
            dataset="OSCAR",
            dataset_id=COLLECTION_SHORTNAME,
            variable="u_v",
            start_datetime=d,
            end_datetime=d,
            bbox=(5.0, 30.0, 45.0, 105.0),
            depth_range=(0, 0),
            output_file=out_path,
            status="COMPLETE"
        )

    final_missing = [d for d in date_range if not os.path.exists(os.path.join("data/raw/oscar", f"oscar_{d}.nc"))]
    if final_missing:
        raise RuntimeError(f"Still missing {len(final_missing)} OSCAR dates: {final_missing[:5]}")

    print(f"\n[SUCCESS] All {len(date_range)} OSCAR granules acquired, subsetted, and registered successfully!")
    return [p for _, p in sorted(complete_dates)]


if __name__ == "__main__":
    download_oscar_fast("2019-01-01", "2019-09-09", max_workers=6)
