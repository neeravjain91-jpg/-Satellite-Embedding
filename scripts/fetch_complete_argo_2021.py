"""
scripts/fetch_complete_argo_2021.py
Downloads the complete quality-controlled in-situ ARGO archive for Year 2021:
- Period A: 2021-01-01 to 2021-09-09
- Period B: 2021-09-10 to 2021-12-31
- Combined Full Year: 2021-01-01 to 2021-12-31
"""

import os
import sys
import pandas as pd

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from scripts.download_argo import download_argo_profiles

def main():
    print("=" * 80)
    print("ACQUIRING COMPLETE 2021 IN-SITU ARGO PROFILE ARCHIVE")
    print("=" * 80)

    # 1. Download Period A (2021-01-01 to 2021-09-09)
    print("\n--- Step 1: Downloading 2021 Evaluation A ARGO Data ---")
    file_a = download_argo_profiles("2021-01-01", "2021-09-09")
    print(f"Evaluation A file ready: {file_a}")

    # 2. Download Period B (2021-09-10 to 2021-12-31)
    print("\n--- Step 2: Downloading 2021 Evaluation B ARGO Data ---")
    file_b = download_argo_profiles("2021-09-10", "2021-12-31")
    print(f"Evaluation B file ready: {file_b}")

    # 3. Combine into complete full year CSV
    print("\n--- Step 3: Combining into Full Year 2021 ARGO Dataset ---")
    df_a = pd.read_csv(file_a)
    df_b = pd.read_csv(file_b)
    df_full = pd.concat([df_a, df_b], ignore_index=True)
    out_full = os.path.join("data", "raw", "argo", "argo_profiles_2021-01-01_2021-12-31.csv")
    df_full.to_csv(out_full, index=False)
    print(f"Successfully saved complete 2021 full-year ARGO profiles: {len(df_full):,} rows to {out_full}")

if __name__ == "__main__":
    main()
