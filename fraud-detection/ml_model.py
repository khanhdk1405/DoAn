from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.modeling import train_random_forest_model


def train_model():
    features = pd.read_csv(PATHS.features_csv)
    return train_random_forest_model(features)
