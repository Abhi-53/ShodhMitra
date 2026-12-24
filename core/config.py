"""Central configuration. Values come from the .env file (never hard-code keys)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("SHODHMITRA_DATA_DIR", ROOT / "data"))
PDF_DIR = DATA_DIR / "pdfs"
OUTPUT_DIR = DATA_DIR / "outputs"
CHROMA_DIR = DATA_DIR / "chroma"
EXPERIMENTS_DIR = Path(os.getenv("SHODHMITRA_EXPERIMENTS_DIR", DATA_DIR / "experiments"))
DB_PATH = DATA_DIR / "shodhmitra.db"

for _d in (DATA_DIR, PDF_DIR, OUTPUT_DIR, CHROMA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- LLM providers -------------------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# Main and "lite" Gemini models. Change these if Google renames models;
# check the free models listed in Google AI Studio.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_LITE_MODEL = os.getenv("GEMINI_LITE_MODEL", "gemini-3.5-flash-lite")
# Used automatically if the models above are renamed or retired.
GEMINI_ALIAS_MODEL = os.getenv("GEMINI_ALIAS_MODEL", "gemini-flash-latest")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Requests per minute we allow ourselves (kept below the free limits).
LLM_RPM = int(os.getenv("LLM_RPM", "8"))

# Set MOCK_LLM=1 to run the whole app without any API key (offline demo / tests).
MOCK_LLM = os.getenv("MOCK_LLM", "0") == "1"

# --- Paper sources -------------------------------------------------------
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "")  # optional, OpenAlex "polite pool"
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
IEEE_API_KEY = os.getenv("IEEE_API_KEY", "")
HTTP_TIMEOUT = 25

# --- Pipeline defaults ---------------------------------------------------
DEFAULT_DEEP_PAPERS = int(os.getenv("DEFAULT_DEEP_PAPERS", "10"))
RESULTS_PER_SOURCE = int(os.getenv("RESULTS_PER_SOURCE", "15"))
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
CHUNKS_PER_PAPER_FOR_ANALYSIS = 8

APP_NAME = "ShodhMitra"

DISCLAIMER = (
    "This is AI-generated guidance based on the papers retrieved, not a guaranteed result. "
    "Confidence scores come from a fixed checklist, not a true probability. "
    "Verify before relying on it."
)
