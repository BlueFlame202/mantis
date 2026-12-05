"""Where experiments read and write. Every experiment resolves paths from here, so the whole
project can be moved (or the results folder redirected) in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
