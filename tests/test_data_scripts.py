"""Runs the standalone validation scripts (the ones with a main() and an exit code
instead of test_* functions) so pytest reports them too.

Scripts are found by scanning for files that define no test, so a new one can't be
forgotten. Each still runs on its own, with its full report and flags:
    python tests/build_dataset/test_final_dataset.py --strict
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.build_dataset.paths import OUTPUT_PATH, US_OUTPUT_PATH

TESTS = Path(__file__).resolve().parent
SCRIPTS = [p for p in sorted(TESTS.rglob("test_*.py"))
           if p.name != "test_utils.py" and not re.search(r"^\s*def test_", p.read_text(), re.M)]
LIVE = sorted(TESTS.rglob("validate_*.py"))


@pytest.mark.parametrize("script", [
    *(pytest.param(p, id=p.stem) for p in SCRIPTS),
    *(pytest.param(p, id=p.stem, marks=pytest.mark.live) for p in LIVE),
])
def test_script_exits_clean(script):
    dataset = US_OUTPUT_PATH if "_us_" in script.name else OUTPUT_PATH
    if not dataset.exists():
        pytest.skip(f"{dataset.name} not built")
    run = subprocess.run([sys.executable, str(script)], cwd=TESTS.parent,
                         capture_output=True, text=True)
    assert run.returncode == 0, (run.stdout + run.stderr)[-4000:]
