"""
scripts/remediation_phase4_argo_download.py

Downloads COMPLETE UNFILTERED IFREMER ERDDAP ArgoFloats observations with
actual salinity (psal, psal_qc), pressure (pres, pres_qc), temperature
(temp, temp_qc), position_qc, and time_qc over 5-30 N, 45-105 E, 0-1050 dbar
for BOTH:
  - 2021 Full Year (2021-01-01 to 2021-12-31)
  - 2019 Eval A    (2019-01-01 to 2019-09-09)

Saves strictly to NEW remediation paths under data/raw/argo_remediation/
(ZERO modification to historical data/raw/argo/ CSVs!).
Preserves ALL QC flags unfiltered on disk so multi-field QC vs temp-only QC
and position_qc=8 sensitivity can be audited reproducibly.
"""

import os
import io
import json
import time
import hashlib
import calendar
import datetime
import requests
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "data", "raw", "argo_remediation")
os.makedirs(OUT_DIR, exist_ok=True)

ERDDAP_URL = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.csv"
# Use 0..1050 dbar so 1000 m geometric depth (~1008.3 dbar at 15N) +/- 30 m is cleanly bracketed!
BBOX = (5.0, 30.0, 45.0, 105.0)
PRES_RANGE = (0.0, 1050.0)
COLS = "platform_number,time,latitude,longitude,pres,pres_qc,temp,temp_qc,psal,psal_qc,position_qc,time_qc"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def fetch_chunk(start_str, end_str, max_retries=4):
    lat_min, lat_max, lon_min, lon_max = BBOX
    p_min, p_max = PRES_RANGE
    url = (
        f"{ERDDAP_URL}?{COLS}"
        f"&time>={start_str}T00:00:00Z&time<={end_str}T23:59:59Z"
        f"&latitude>={lat_min}&latitude<={lat_max}"
        f"&longitude>={lon_min}&longitude<={lon_max}"
        f"&pres>={p_min}&pres<={p_max}"
    )
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 404:
                return pd.DataFrame()
            r.raise_for_status()
            df = pd.read_csv(
                io.StringIO(r.text),
                skiprows=[1],
                dtype={
                    "platform_number": str,
                    "time": str,
                    "pres_qc": str,
                    "temp_qc": str,
                    "psal_qc": str,
                    "position_qc": str,
                    "time_qc": str,
                },
                low_memory=False,
            )
            return df
        except Exception as ex:
            print(f"    [Attempt {attempt}/{max_retries}] {start_str}..{end_str} error: {ex}")
            if attempt == max_retries:
                raise
            time.sleep(3 * attempt)


def download_period(label, chunks, out_csv):
    print(f"\n=== Downloading UNFILTERED ARGO ({label}) -> {os.path.relpath(out_csv, ROOT)} ===")
    if os.path.exists(out_csv) and os.path.getsize(out_csv) > 1000:
        print(f"  Already exists ({os.path.getsize(out_csv):,} bytes); skipping re-download.")
        return {"path": os.path.relpath(out_csv, ROOT), "sha256": sha256_file(out_csv), "cached": True}

    dfs = []
    for s_str, e_str in chunks:
        t0 = time.time()
        df = fetch_chunk(s_str, e_str)
        print(f"  {s_str} .. {e_str}: {len(df):8,d} rows ({time.time()-t0:.1f}s)")
        if len(df) > 0:
            dfs.append(df)
        time.sleep(0.3)

    full_df = pd.concat(dfs, ignore_index=True)
    full_df.to_csv(out_csv, index=False)
    sha = sha256_file(out_csv)
    print(f"  [SAVED] {len(full_df):,} unfiltered rows | SHA-256: {sha}")
    return {
        "path": os.path.relpath(out_csv, ROOT),
        "n_rows": int(len(full_df)),
        "sha256": sha,
        "cached": False,
    }


def main():
    # Monthly chunks for 2021 Full Year
    chunks_2021 = []
    for m in range(1, 13):
        last_d = calendar.monthrange(2021, m)[1]
        chunks_2021.append((f"2021-{m:02d}-01", f"2021-{m:02d}-{last_d:02d}"))

    # Monthly chunks for 2019 Eval A (Jan 1 - Sep 9, 2019)
    chunks_2019 = []
    for m in range(1, 9):
        last_d = calendar.monthrange(2019, m)[1]
        chunks_2019.append((f"2019-{m:02d}-01", f"2019-{m:02d}-{last_d:02d}"))
    chunks_2019.append(("2019-09-01", "2019-09-09"))

    m21 = download_period(
        "2021 Full Year",
        chunks_2021,
        os.path.join(OUT_DIR, "argo_unfiltered_teos10_2021_full_year.csv"),
    )
    m19 = download_period(
        "2019 Eval A",
        chunks_2019,
        os.path.join(OUT_DIR, "argo_unfiltered_teos10_2019_evalA.csv"),
    )

    meta = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_server": ERDDAP_URL,
        "bbox_lat_lon": list(BBOX),
        "pressure_range_dbar": list(PRES_RANGE),
        "variables": COLS.split(","),
        "unfiltered_raw_preservation": True,
        "datasets": {"2021_full_year": m21, "2019_evalA": m19},
    }
    with open(os.path.join(OUT_DIR, "download_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("\n[DONE] Unfiltered TEOS-10 ARGO acquisition complete.")


if __name__ == "__main__":
    main()
