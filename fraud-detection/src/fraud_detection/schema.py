from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class TransferEvent:
    transfer_id: str
    sender_account: str
    receiver_account: str
    sender_bank: str
    receiver_bank: str
    amount: float
    currency: str
    payment_format: str
    channel: str
    event_time: str
    is_laundering: int

    @property
    def timestamp(self) -> datetime:
        return datetime.fromisoformat(self.event_time)

    @property
    def pair_key(self) -> str:
        return f"{self.sender_account}|{self.receiver_account}"

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> "TransferEvent":
        return cls(
            transfer_id=str(payload["transfer_id"]),
            sender_account=str(payload["sender_account"]),
            receiver_account=str(payload["receiver_account"]),
            sender_bank=str(payload["sender_bank"]),
            receiver_bank=str(payload["receiver_bank"]),
            amount=float(payload["amount"]),
            currency=str(payload.get("currency", "USD")),
            payment_format=str(payload.get("payment_format", "WIRE")),
            channel=str(payload.get("channel", "ONLINE_BANKING")),
            event_time=str(payload["event_time"]),
            is_laundering=int(payload.get("is_laundering", 0)),
        )

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AlertRecord:
    transfer_id: str
    sender_account: str
    receiver_account: str
    score: float
    threshold: float
    alert_level: str
    reason: str
    event_time: str

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DecisionRecord:
    transfer_id: str
    sender_account: str
    receiver_account: str
    score: float
    decision: str
    reason: str
    event_time: str

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
