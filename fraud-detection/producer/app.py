from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.pipeline import replay_history_dataset


if __name__ == "__main__":
    summary = replay_history_dataset(force_regenerate=False)
    print(json.dumps(summary, indent=2, ensure_ascii=True))
