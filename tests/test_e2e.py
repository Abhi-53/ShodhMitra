"""Runs the internal end-to-end evaluation (tests/e2e/run_review.py) in a separate process."""
import subprocess
import sys
from pathlib import Path


def test_end_to_end_review(tmp_path):
    script = Path(__file__).resolve().parent / "e2e" / "run_review.py"
    res = subprocess.run([sys.executable, str(script), str(tmp_path), "--quick", "--no-ui"],
                         capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-2000:]
    assert (tmp_path / "evaluation_checklist.md").exists()
