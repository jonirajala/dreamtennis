import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DREAMTENNIS_DATA", "/data/dreamtennis"))  # datasets, packs, runs
CHECKS = ROOT / "checks"  # pictures and videos for human review
