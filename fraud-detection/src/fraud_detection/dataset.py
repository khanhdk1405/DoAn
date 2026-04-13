from __future__ import annotations

import random
from datetime import datetime, timedelta

import pandas as pd

from .config import PATHS, ensure_directories
from .schema import TransferEvent


BANKS = ["Bank_A", "Bank_B", "Bank_C", "Bank_D", "Bank_E"]
PAYMENT_FORMATS = ["ACH", "FAST", "WIRE", "SWIFT"]
CHANNELS = ["ONLINE_BANKING", "MOBILE_APP", "CORPORATE_PORTAL"]


def _build_accounts(num_accounts: int) -> list[dict[str, str]]:
    accounts: list[dict[str, str]] = []
    for index in range(num_accounts):
        bank = BANKS[index % len(BANKS)]
        accounts.append({"account_id": f"ACC-{index + 1:04d}", "bank": bank})
    return accounts


def generate_demo_dataset(
    num_transactions: int = 2800,
    num_accounts: int = 240,
    seed: int = 42,
) -> pd.DataFrame:
    rng = random.Random(seed)
    accounts = _build_accounts(num_accounts)
    risky_ring = accounts[10:22]
    high_risk_senders = accounts[22:36]
    exit_accounts = accounts[36:48]
    normal_accounts = accounts[48:]

    current_time = datetime(2026, 1, 1, 8, 0, 0)
    records: list[dict[str, object]] = []

    for index in range(num_transactions):
        suspicious = index % 11 == 0 or (index % 29 == 0 and index > 50)

        if suspicious:
            sender_pool = high_risk_senders if index % 4 else risky_ring + normal_accounts[:20]
            sender = rng.choice(sender_pool)
            if index % 3 == 0:
                receiver = risky_ring[index % len(risky_ring)]
            elif index % 5 == 0:
                receiver = rng.choice(exit_accounts)
            else:
                receiver = rng.choice(risky_ring + exit_accounts)

            if rng.random() < 0.35:
                amount = round(rng.uniform(2500, 7800), 2)
            else:
                amount = round(rng.uniform(7000, 18000), 2)
            payment_format = rng.choice(["WIRE", "SWIFT", "FAST"])
            channel = "ONLINE_BANKING" if rng.random() < 0.8 else "MOBILE_APP"
            current_time += timedelta(seconds=rng.randint(25, 240))
            label = 1
        else:
            sender = rng.choice(normal_accounts + high_risk_senders)
            receiver = rng.choice(normal_accounts + exit_accounts)
            while receiver["account_id"] == sender["account_id"]:
                receiver = rng.choice(normal_accounts + exit_accounts)

            if rng.random() < 0.12:
                amount = round(rng.uniform(6000, 15000), 2)
                payment_format = rng.choice(["WIRE", "SWIFT", "ACH"])
                channel = "CORPORATE_PORTAL"
                current_time += timedelta(seconds=rng.randint(45, 420))
            else:
                base_amount = rng.lognormvariate(6.6, 0.55)
                amount = round(min(base_amount, 12_000), 2)
                payment_format = rng.choice(PAYMENT_FORMATS)
                channel = rng.choice(CHANNELS)
                current_time += timedelta(seconds=rng.randint(90, 900))
            label = 0

        records.append(
            {
                "transfer_id": f"TX-{index + 1:06d}",
                "sender_account": sender["account_id"],
                "receiver_account": receiver["account_id"],
                "sender_bank": sender["bank"],
                "receiver_bank": receiver["bank"],
                "amount": amount,
                "currency": "USD",
                "payment_format": payment_format,
                "channel": channel,
                "event_time": current_time.isoformat(sep=" "),
                "is_laundering": label,
            }
        )

    frame = pd.DataFrame.from_records(records)
    frame = frame.sort_values(["event_time", "transfer_id"]).reset_index(drop=True)
    return frame


def load_or_create_dataset(force_regenerate: bool = False) -> pd.DataFrame:
    ensure_directories()
    if force_regenerate or not PATHS.raw_dataset.exists():
        dataset = generate_demo_dataset()
        dataset.to_csv(PATHS.raw_dataset, index=False)
        return dataset

    dataset = pd.read_csv(PATHS.raw_dataset)
    dataset["event_time"] = pd.to_datetime(dataset["event_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return dataset.sort_values(["event_time", "transfer_id"]).reset_index(drop=True)


def split_history_live(frame: pd.DataFrame, history_ratio: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(frame) * history_ratio)
    history = frame.iloc[:split_index].copy().reset_index(drop=True)
    live = frame.iloc[split_index:].copy().reset_index(drop=True)
    return history, live


def dataframe_to_events(frame: pd.DataFrame) -> list[TransferEvent]:
    return [TransferEvent.from_mapping(record) for record in frame.to_dict(orient="records")]
