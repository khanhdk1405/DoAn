from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.pipeline import extract_offline_features


if __name__ == "__main__":
    features = extract_offline_features(force_regenerate=False)
    print(
        json.dumps(
            {"feature_rows": int(len(features)), "feature_path": str(PATHS.features_csv)},
            indent=2,
            ensure_ascii=True,
        )
    )
