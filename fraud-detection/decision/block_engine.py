from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.pipeline import run_block_engine


if __name__ == "__main__":
    scored = pd.read_csv(PATHS.offline_scored)
    _, summary = run_block_engine(scored)
    print(json.dumps(summary, indent=2, ensure_ascii=True))
