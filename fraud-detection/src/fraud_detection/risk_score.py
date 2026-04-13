from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def heuristic_risk(feature_row: dict) -> float:
    score = 0.0
    if feature_row.get("amount", 0) >= 8_000:
        score += 0.18
    if feature_row.get("is_cross_bank", 0):
        score += 0.08
    if feature_row.get("is_wire_or_swift", 0):
        score += 0.07
    if feature_row.get("pair_count_prev", 0) == 0:
        score += 0.06
    if feature_row.get("reverse_pair_count_prev", 0) > 0:
        score += 0.07
    if feature_row.get("minutes_since_sender_prev", 10_000) < 10:
        score += 0.08
    if feature_row.get("sender_unique_receivers_prev", 0) >= 6:
        score += 0.05
    if feature_row.get("sender_alert_count_prev", 0) > 0:
        score += 0.12
    if feature_row.get("sender_block_count_prev", 0) > 0:
        score += 0.12
    return min(score, 0.42)


def blend_risk_scores(model_scores: Iterable[float], feature_frame: pd.DataFrame) -> pd.Series:
    base = pd.Series(model_scores, index=feature_frame.index, dtype=float)
    heuristics = feature_frame.apply(lambda row: heuristic_risk(row.to_dict()), axis=1)
    return np.clip(base * 0.72 + heuristics, 0.0, 1.0)
