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
from fraud_detection.modeling import train_random_forest_model


if __name__ == "__main__":
    features = pd.read_csv(PATHS.features_csv)
    summary = train_random_forest_model(features)
    printable = {key: value for key, value in summary.items() if key != "scored_test"}
    print(json.dumps(printable, indent=2, ensure_ascii=True))
