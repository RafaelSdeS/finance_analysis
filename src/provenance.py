"""provenance.py — which code and library versions produced an artifact. Shared by the three stages."""

import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("pandas", "numpy", "pyarrow", "yfinance", "lightgbm", "scikit-learn", "cvxpy", "osqp")


def _git(*args) -> str | None:
    try:
        run = subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)
    except OSError:
        return None
    return run.stdout.strip() if run.returncode == 0 else None


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def provenance() -> dict:
    """`git_dirty`: code or pins differ from `git_commit` (untracked files count), so checking
    that commit out does not reproduce the artifact. None when git can't tell."""
    changes = _git("status", "--porcelain", "--", "src", "requirements.txt", "requirements.lock")
    return {
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        "git_dirty": None if changes is None else bool(changes),
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in PACKAGES},
    }
