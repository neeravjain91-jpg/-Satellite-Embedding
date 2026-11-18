"""
scripts/remediation_phase8_manifest.py

Generates results/remediation/remediation_manifest.json with complete SHA-256
provenance across ALL source, historical-preservation, and remediation artifacts,
and programmatically verifies that zero historical/rejected/production files
were modified.
"""

import os
import json
import hashlib
import datetime
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def sha256_file(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def git_out(args):
    return subprocess.check_output(["git"] + args, cwd=ROOT).decode("utf-8").strip()


def main():
    preserved_expected = {
        "paper/ieee/main.tex": "cf70484fa0e2c66e362e1eb947803a749c39093fa5d1fc0cdf3ef413ea657690",
        "paper/ieee/references.bib": "4e8a02f5a878e837ed834540e2c46cdb5685db8b01377dac87b40836a36d848f",
        "paper/ieee/manuscript.pdf": "f9f34735d514d6deec6ac9718053b1c2f68fdc7f3f56aa116457b6ae6c02c73e",
        "paper/ieee/manuscript.docx": "ab08c1677e017eab1d57a8667ab28b34d90785ecde5287c4531891b334b3431d",
        "paper/ieee/SOURCE_TRACEABILITY.md": "f193ca677de2e869aa98abff4f0024dfc84912047b1a08cf29dd08252cb1b027",
        "results/B8.json": "9030942e3bc677be1bd4d3b0df707833f565a544ae69591dc9cb32a40fc707dd",
        "results/exploratory/b8_checkpoint.pt": "c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30",
        "results/exploratory/b10_checkpoint.pt": "70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576",
        "results/exploratory/b11_checkpoint.pt": "4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3",
        "results/exploratory/b9_train_climatology.npz": "8233d6821a92898f4c9d28981b0738e61715852957eb81825db4595d680268f2",
        "results/exploratory/hybrid_d1_locked_config.json": "46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63",
        "data/metadata/tabular_scaler_stats.json": "b8e8d63e1891a5d05c98e0540d5fd57a134d8dcfacf468896e28d401336a1199",
    }
    preservation_check = {}
    for rel, exp in preserved_expected.items():
        got = sha256_file(rel)
        assert got == exp, f"PRESERVATION VIOLATION on {rel}: {got} != {exp}"
        preservation_check[rel] = {"sha256": got, "verified_unchanged": True}

    main_sha = git_out(["rev-parse", "main"])
    assert main_sha == "3b71b08122144224ad225c4012ec6459e457f22e", f"main branch changed: {main_sha}"

    # Inventory all remediation files under results/remediation/ and reports/remediation/
    rem_artifacts = {}
    for base in ["results/remediation", "reports/remediation", "preprocessing/remediation_basins.py",
                 "preprocessing/remediation_grid_climatology.py", "tests/test_remediation_climatology.py"]:
        full = os.path.join(ROOT, base)
        if os.path.isfile(full):
            rem_artifacts[base] = {"sha256": sha256_file(base), "bytes": os.path.getsize(full)}
        elif os.path.isdir(full):
            for dp, _, fns in os.walk(full):
                for fn in sorted(fns):
                    if fn == "remediation_manifest.json":
                        continue
                    rel = os.path.relpath(os.path.join(dp, fn), ROOT).replace("\\", "/")
                    rem_artifacts[rel] = {
                        "sha256": sha256_file(rel),
                        "bytes": os.path.getsize(os.path.join(dp, fn)),
                    }

    manifest = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": git_out(["rev-parse", "--abbrev-ref", "HEAD"]),
        "base_adversarial_review_commit": "5744bde7ae829d3b5e4849408124468ded0b1de4",
        "production_main_commit_verified_unchanged": main_sha,
        "historical_preservation_checks": preservation_check,
        "remediation_artifacts": rem_artifacts,
    }
    out_path = os.path.join(ROOT, "results/remediation/remediation_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DONE] Verified 100% historical preservation & main unchanged. Indexed {len(rem_artifacts)} remediation artifacts in {out_path}")


if __name__ == "__main__":
    main()
