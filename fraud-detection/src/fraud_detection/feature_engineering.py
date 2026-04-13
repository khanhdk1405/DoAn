from __future__ import annotations

import numpy as np
import pandas as pd

from .graph_store import LocalGraphStore
from .schema import TransferEvent


IDENTIFIER_COLUMNS = ["transfer_id", "event_time", "sender_account", "receiver_account", "dataset_split"]
TARGET_COLUMN = "is_laundering"


def build_feature_frame(transfers: pd.DataFrame) -> pd.DataFrame:
    store = LocalGraphStore(state_path=None)
    rows: list[dict] = []
    ordered = transfers.sort_values(["event_time", "transfer_id"]).reset_index(drop=True)

    for payload in ordered.to_dict(orient="records"):
        event = TransferEvent.from_mapping(payload)
        rows.append(store.preview_features(event))
        store.ingest_transfer(event)

    frame = pd.DataFrame(rows)
    frame["amount_log1p"] = np.log1p(frame["amount"].clip(lower=0))
    frame["pair_avg_amount_prev"] = frame["pair_total_amount_prev"] / frame["pair_count_prev"].replace(0, 1)
    frame["sender_amount_velocity_prev"] = frame["sender_outgoing_amount_prev"] / frame["sender_outgoing_count_prev"].replace(0, 1)
    frame["receiver_amount_velocity_prev"] = frame["receiver_incoming_amount_prev"] / frame["receiver_incoming_count_prev"].replace(0, 1)
    frame = frame.fillna(0)
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.columns
        if column not in IDENTIFIER_COLUMNS + [TARGET_COLUMN]
    ]
