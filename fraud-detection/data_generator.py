from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.dataset import load_or_create_dataset


if __name__ == "__main__":
    dataset = load_or_create_dataset(force_regenerate=True)
    print(f"Generated {len(dataset)} rows at {PATHS.raw_dataset}")
