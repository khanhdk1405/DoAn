from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.pipeline import run_end_to_end


if __name__ == "__main__":
    summary = run_end_to_end(force_regenerate=False, live_messages=250)
    print(json.dumps(summary, indent=2, ensure_ascii=True))
