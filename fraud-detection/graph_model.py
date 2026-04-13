from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.graph_store import LocalGraphStore


def build_graph(limit: int = 120):
    return LocalGraphStore(PATHS.graph_state).build_networkx_graph(limit=limit)


def detect_fraud(graph_store: LocalGraphStore | None = None):
    store = graph_store or LocalGraphStore(PATHS.graph_state)
    return [item["account_id"] for item in store.suspicious_accounts(top_n=10)]
