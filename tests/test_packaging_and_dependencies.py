"""Contract checks for pyproject.toml and requirements.txt dependency manifests."""

from pathlib import Path
import re
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_requirements_file(path: Path) -> list[str]:
    """Read non-empty, non-comment requirement lines from a pip requirements file."""
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(stripped)
    return lines


def test_pyproject_toml_declares_project_and_pytest_config():
    """Verify pyproject.toml parses cleanly with Python >=3.11 and pytest settings."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "Missing pyproject.toml at repository root"

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    assert project.get("name") == "satellite-embedding"
    assert project.get("requires-python") == ">=3.11"
    assert len(project.get("dependencies", [])) >= 15

    pytest_cfg = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
    assert pytest_cfg.get("pythonpath") == ["."]
    assert pytest_cfg.get("testpaths") == ["tests"]


def test_requirements_txt_matches_pyproject_and_uses_portable_specifiers():
    """Verify requirements.txt aligns with pyproject.toml without local wheel tags."""
    req_path = REPO_ROOT / "requirements.txt"
    assert req_path.is_file(), "Missing requirements.txt at repository root"

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    req_lines = _parse_requirements_file(req_path)
    assert req_lines, "requirements.txt must not be empty"

    parsed_reqs = {}
    for line in req_lines:
        assert "+cpu" not in line and "file://" not in line, f"Non-portable specifier: {line}"
        req = Requirement(line)
        assert req.specifier, f"Expected version bounds for {line}"
        parsed_reqs[canonicalize_name(req.name)] = str(req)

    expected_lines = (
        pyproject["project"]["dependencies"]
        + pyproject["project"]["optional-dependencies"]["dev"]
    )
    expected_reqs = {
        canonicalize_name(Requirement(spec).name): str(Requirement(spec))
        for spec in expected_lines
    }

    assert set(parsed_reqs.keys()) == set(expected_reqs.keys())
    for pkg_name, expected_spec in expected_reqs.items():
        assert parsed_reqs[pkg_name] == expected_spec


def test_core_runtime_packages_are_declared():
    """Verify every core third-party package used by models/ and preprocessing/ is declared."""
    req_lines = _parse_requirements_file(REPO_ROOT / "requirements.txt")
    declared = {canonicalize_name(Requirement(line).name) for line in req_lines}

    required_packages = {
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "torch",
        "xarray",
        "zarr",
        "dask",
        "h5netcdf",
        "netcdf4",
        "pyyaml",
        "requests",
        "copernicusmarine",
        "podaac-data-subscriber",
        "fastapi",
        "pydantic",
        "uvicorn",
        "pytest",
    }
    missing = required_packages - declared
    assert not missing, f"Missing required packages from requirements.txt: {sorted(missing)}"

    # Confirm versions in requirements.txt do not contain unpinned wildcards
    for line in req_lines:
        assert not re.search(r"\*", line), f"Wildcard version not allowed: {line}"
