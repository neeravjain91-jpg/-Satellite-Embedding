"""
scripts/sync_manifest_and_checksums.py
Reconciles manifest status and SHA-256 checksums for all authentic raw data files on disk.
Ensures that all valid files in data/raw/ have:
- status: "COMPLETE"
- size: actual file size
- checksum: actual computed SHA-256
- recorded in data/manifests/download_manifest.json
- recorded in data/manifests/download_manifest.csv
- recorded in data/checksums.csv
"""

import os
import sys
import json
import glob
import hashlib
import pandas as pd
from datetime import datetime, timezone

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from scripts.manifest_manager import compute_sha256, MANIFEST_JSON_PATH, MANIFEST_CSV_PATH, CHECKSUMS_CSV_PATH


def sync_manifest():
    print("=" * 80)
    print("SYNCHRONIZING DOWNLOAD MANIFEST & CHECKSUMS WITH VALID FILES ON DISK")
    print("=" * 80)

    # 1. Load existing manifest
    if os.path.exists(MANIFEST_JSON_PATH):
        with open(MANIFEST_JSON_PATH, "r") as f:
            manifest = json.load(f)
    else:
        manifest = {}

    chunks = manifest.get("chunks", manifest)

    # 2. Load existing checksums
    checksum_rows = []
    seen_files = set()
    if os.path.exists(CHECKSUMS_CSV_PATH):
        df_ck = pd.read_csv(CHECKSUMS_CSV_PATH)
        for _, row in df_ck.iterrows():
            fp = str(row["filepath"]).replace("\\", "/")
            seen_files.add(fp)
            checksum_rows.append({
                "timestamp": row.get("timestamp", datetime.now(timezone.utc).isoformat()),
                "filepath": fp,
                "sha256": str(row["sha256"]),
                "size_bytes": int(row.get("size_bytes", 0))
            })

    # 3. Scan all raw files on disk
    raw_files = sorted(glob.glob("data/raw/**/*.nc", recursive=True) + glob.glob("data/raw/**/*.csv", recursive=True))
    print(f"Scanned {len(raw_files)} authentic raw data files on disk.")

    updated_count = 0
    added_ck_count = 0

    for raw_f in raw_files:
        norm_f = raw_f.replace("\\", "/")
        if not os.path.exists(norm_f) or os.path.getsize(norm_f) == 0:
            continue

        f_size = os.path.getsize(norm_f)

        # Match chunk in manifest
        matched_chunk_key = None
        for k, v in chunks.items():
            out_f = str(v.get("output_file", "")).replace("\\", "/")
            if out_f == norm_f or os.path.basename(out_f) == os.path.basename(norm_f):
                matched_chunk_key = k
                break

        # If chunk found in manifest and needs update
        if matched_chunk_key:
            rec = chunks[matched_chunk_key]
            if rec.get("status") != "COMPLETE" or not rec.get("checksum"):
                sha = compute_sha256(norm_f)
                rec["status"] = "COMPLETE"
                rec["checksum"] = sha
                rec["size"] = f_size
                rec["output_file"] = norm_f
                rec["timestamp"] = datetime.now(timezone.utc).isoformat()
                chunks[matched_chunk_key] = rec
                updated_count += 1
                current_sha = sha
            else:
                current_sha = rec.get("checksum")
        else:
            current_sha = None

        # Check checksums.csv
        if norm_f not in seen_files:
            if not current_sha:
                current_sha = compute_sha256(norm_f)
            checksum_rows.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "filepath": norm_f,
                "sha256": current_sha,
                "size_bytes": f_size
            })
            seen_files.add(norm_f)
            added_ck_count += 1

    # 4. Save updated manifest
    if "chunks" in manifest:
        manifest["chunks"] = chunks
    else:
        manifest = chunks

    with open(MANIFEST_JSON_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    df_manifest = pd.DataFrame(list(chunks.values()))
    df_manifest.to_csv(MANIFEST_CSV_PATH, index=False)

    df_checksums = pd.DataFrame(checksum_rows)
    df_checksums.to_csv(CHECKSUMS_CSV_PATH, index=False)

    print(f"[COMPLETE] Updated {updated_count} manifest chunks to COMPLETE.")
    print(f"[COMPLETE] Added {added_ck_count} missing records to data/checksums.csv.")
    print(f"Total manifest chunks: {len(chunks)}")
    print(f"Total checksum entries: {len(df_checksums)}")


if __name__ == "__main__":
    sync_manifest()
