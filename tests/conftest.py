import os
import sys
import tempfile
from pathlib import Path

# Isolated data folder and offline mock LLM for every test run.
_tmp = tempfile.mkdtemp(prefix="shodhmitra_test_")
os.environ["SHODHMITRA_DATA_DIR"] = _tmp
os.environ["MOCK_LLM"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
