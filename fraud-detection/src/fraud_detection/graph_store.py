from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import networkx as nx

from .io_utils import read_json, write_json
from .schema import AlertRecord, DecisionRecord, TransferEvent


def _default_account(bank: str | None = None) -> dict[str, Any]:
    return {
        "bank": bank or "UNKNOWN",
        "incoming_count": 0,
        "outgoing_count": 0,
        "incoming_amount": 0.0,
        "outgoing_amount": 0.0,
        "unique_senders": [],
        "unique_receivers": [],
        "last_incoming_time": None,
        "last_outgoing_time": None,
        "alert_count": 0,
        "block_count": 0,
    }


def _default_pair() -> dict[str, Any]:
    return {
        "count": 0,
        "total_amount": 0.0,
        "last_event_time": None,
    }


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


class LocalGraphStore:
    def __init__(self, state_path: Path | None = None) -> None:
        self.state_path = state_path
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_path is None:
            return {
                "accounts": {},
                "pairs": {},
                "transfers": [],
                "alerts": [],
                "decisions": [],
            }
        default = {
            "accounts": {},
            "pairs": {},
            "transfers": [],
            "alerts": [],
            "decisions": [],
        }
        return read_json(self.state_path, default)

    def _save_state(self) -> None:
        if self.state_path is not None:
            write_json(self.state_path, self.state)

    def reset(self) -> None:
        self.state = {
            "accounts": {},
            "pairs": {},
            "transfers": [],
            "alerts": [],
            "decisions": [],
        }
        self._save_state()

    def preview_features(self, event: TransferEvent) -> dict[str, Any]:
        sender = self.state["accounts"].get(event.sender_account, _default_account(event.sender_bank))
        receiver = self.state["accounts"].get(event.receiver_account, _default_account(event.receiver_bank))
        pair = self.state["pairs"].get(event.pair_key, _default_pair())
        reverse_pair = self.state["pairs"].get(f"{event.receiver_account}|{event.sender_account}", _default_pair())
        timestamp = event.timestamp
        sender_last = _parse_iso(sender["last_outgoing_time"])
        receiver_last = _parse_iso(receiver["last_incoming_time"])

        def elapsed_minutes(last_time: datetime | None) -> float:
            if last_time is None:
                return 10_000.0
            return max((timestamp - last_time).total_seconds() / 60.0, 0.0)

        sender_receivers = set(sender["unique_receivers"])
        receiver_senders = set(receiver["unique_senders"])

        return {
            "transfer_id": event.transfer_id,
            "event_time": event.event_time,
            "sender_account": event.sender_account,
            "receiver_account": event.receiver_account,
            "amount": float(event.amount),
            "hour_of_day": timestamp.hour,
            "day_of_week": timestamp.weekday(),
            "is_cross_bank": int(event.sender_bank != event.receiver_bank),
            "is_round_amount": int(event.amount % 1000 == 0 or event.amount % 500 == 0),
            "is_wire_or_swift": int(event.payment_format in {"WIRE", "SWIFT"}),
            "channel_online": int(event.channel == "ONLINE_BANKING"),
            "sender_outgoing_count_prev": sender["outgoing_count"],
            "sender_outgoing_amount_prev": sender["outgoing_amount"],
            "sender_incoming_count_prev": sender["incoming_count"],
            "sender_unique_receivers_prev": len(sender_receivers),
            "receiver_incoming_count_prev": receiver["incoming_count"],
            "receiver_incoming_amount_prev": receiver["incoming_amount"],
            "receiver_outgoing_count_prev": receiver["outgoing_count"],
            "receiver_unique_senders_prev": len(receiver_senders),
            "pair_count_prev": pair["count"],
            "pair_total_amount_prev": pair["total_amount"],
            "reverse_pair_count_prev": reverse_pair["count"],
            "shared_counterparties_prev": len(sender_receivers.intersection(receiver_senders)),
            "minutes_since_sender_prev": elapsed_minutes(sender_last),
            "minutes_since_receiver_prev": elapsed_minutes(receiver_last),
            "sender_alert_count_prev": sender["alert_count"],
            "sender_block_count_prev": sender["block_count"],
            "receiver_alert_count_prev": receiver["alert_count"],
            "is_laundering": event.is_laundering,
        }

    def ingest_transfer(self, event: TransferEvent) -> dict[str, Any]:
        sender = deepcopy(self.state["accounts"].get(event.sender_account, _default_account(event.sender_bank)))
        receiver = deepcopy(self.state["accounts"].get(event.receiver_account, _default_account(event.receiver_bank)))
        pair = deepcopy(self.state["pairs"].get(event.pair_key, _default_pair()))

        sender["bank"] = event.sender_bank
        receiver["bank"] = event.receiver_bank
        sender["outgoing_count"] += 1
        sender["outgoing_amount"] += float(event.amount)
        sender["unique_receivers"] = sorted(set(sender["unique_receivers"]) | {event.receiver_account})
        sender["last_outgoing_time"] = event.event_time

        receiver["incoming_count"] += 1
        receiver["incoming_amount"] += float(event.amount)
        receiver["unique_senders"] = sorted(set(receiver["unique_senders"]) | {event.sender_account})
        receiver["last_incoming_time"] = event.event_time

        pair["count"] += 1
        pair["total_amount"] += float(event.amount)
        pair["last_event_time"] = event.event_time

        self.state["accounts"][event.sender_account] = sender
        self.state["accounts"][event.receiver_account] = receiver
        self.state["pairs"][event.pair_key] = pair
        self.state["transfers"].append(event.to_record())
        self._save_state()
        return pair

    def record_alert(self, alert: AlertRecord) -> None:
        self.state["alerts"].append(alert.to_record())
        for account_id in (alert.sender_account, alert.receiver_account):
            account = deepcopy(self.state["accounts"].get(account_id, _default_account()))
            account["alert_count"] += 1
            self.state["accounts"][account_id] = account
        self._save_state()

    def record_decision(self, decision: DecisionRecord) -> None:
        self.state["decisions"].append(decision.to_record())
        if decision.decision == "BLOCK":
            for account_id in (decision.sender_account, decision.receiver_account):
                account = deepcopy(self.state["accounts"].get(account_id, _default_account()))
                account["block_count"] += 1
                self.state["accounts"][account_id] = account
        self._save_state()

    def build_networkx_graph(self, limit: int = 250) -> nx.DiGraph:
        graph = nx.DiGraph()
        recent_transfers = self.state["transfers"][-limit:]
        for transfer in recent_transfers:
            graph.add_node(transfer["sender_account"], bank=transfer["sender_bank"])
            graph.add_node(transfer["receiver_account"], bank=transfer["receiver_bank"])
            graph.add_edge(
                transfer["sender_account"],
                transfer["receiver_account"],
                weight=float(transfer["amount"]),
                transfer_id=transfer["transfer_id"],
            )
        return graph

    def suspicious_accounts(self, top_n: int = 10) -> list[dict[str, Any]]:
        ranking: list[dict[str, Any]] = []
        for account_id, metrics in self.state["accounts"].items():
            risk_score = metrics["alert_count"] * 1.0 + metrics["block_count"] * 2.0
            if risk_score <= 0:
                continue
            ranking.append(
                {
                    "account_id": account_id,
                    "bank": metrics["bank"],
                    "alert_count": metrics["alert_count"],
                    "block_count": metrics["block_count"],
                    "outgoing_count": metrics["outgoing_count"],
                    "incoming_count": metrics["incoming_count"],
                    "risk_score": risk_score,
                }
            )
        ranking.sort(key=lambda item: item["risk_score"], reverse=True)
        return ranking[:top_n]

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.state)
