from __future__ import annotations

from typing import Any

import joblib
import pandas as pd

from .config import DEFAULT_ALERT_THRESHOLD, DEFAULT_DECISION_BANDS, PATHS
from .feature_engineering import TARGET_COLUMN
from .io_utils import read_json, write_json
from .risk_score import blend_risk_scores
from .schema import AlertRecord, DecisionRecord, TransferEvent


def load_model_bundle() -> tuple[Any, list[str]]:
    # Cache the loaded model bundle in-memory to avoid repeated disk loads
    # and enable parallel predict if supported by the model implementation.
    global _CACHED_MODEL_BUNDLE
    try:
        _CACHED_MODEL_BUNDLE
    except NameError:
        _CACHED_MODEL_BUNDLE = None

    if _CACHED_MODEL_BUNDLE is None:
        bundle = joblib.load(PATHS.model_bundle)
        # if model exposes n_jobs, set to use all CPUs for faster inference
        try:
            setattr(bundle["model"], "n_jobs", -1)
        except Exception:
            pass
        _CACHED_MODEL_BUNDLE = bundle

    return _CACHED_MODEL_BUNDLE["model"], list(_CACHED_MODEL_BUNDLE["features"])


def load_threshold_config() -> dict[str, Any]:
    return read_json(
        PATHS.threshold_file,
        {
            "best_threshold": DEFAULT_ALERT_THRESHOLD,
            "decision_bands": DEFAULT_DECISION_BANDS,
        },
    )


def score_feature_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    model, columns = load_model_bundle()
    threshold_config = load_threshold_config()
    threshold = float(threshold_config.get("best_threshold", DEFAULT_ALERT_THRESHOLD))

    scored = frame.copy()
    scored["score"] = blend_risk_scores(model.predict_proba(scored[columns])[:, 1], scored)
    scored["predicted_label"] = (scored["score"] >= threshold).astype(int)
    return scored, threshold


def build_alert_level(score: float) -> str:
    if score >= 0.95:
        return "critical"
    if score >= 0.85:
        return "high"
    if score >= 0.75:
        return "medium"
    return "low"


def build_alert_reason(feature_row: dict[str, Any]) -> str:
    reasons: list[str] = []
    if feature_row["is_cross_bank"]:
        reasons.append("cross_bank")
    if feature_row["pair_count_prev"] == 0:
        reasons.append("new_pair")
    if feature_row["reverse_pair_count_prev"] > 0:
        reasons.append("reverse_flow")
    if feature_row["sender_alert_count_prev"] > 0:
        reasons.append("repeat_sender")
    if feature_row["minutes_since_sender_prev"] < 5:
        reasons.append("burst_pattern")
    if feature_row["is_wire_or_swift"]:
        reasons.append("wire_swift")
    return ",".join(reasons[:4]) or "model_score"


def create_alerts(scored_frame: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, dict[str, Any]]:
    alerts = scored_frame.loc[scored_frame["score"] >= threshold].copy()
    if alerts.empty:
        summary = {"alert_count": 0, "threshold": threshold, "top_alerts": []}
        write_json(PATHS.offline_alert_summary, summary)
        alerts.to_csv(PATHS.offline_alerts, index=False)
        return alerts, summary

    alerts["alert_level"] = alerts["score"].map(build_alert_level)
    alerts["alert_reason"] = alerts.apply(lambda row: build_alert_reason(row.to_dict()), axis=1)
    alerts = alerts.sort_values("score", ascending=False).reset_index(drop=True)

    summary = {
        "alert_count": int(len(alerts)),
        "threshold": round(float(threshold), 4),
        "top_alerts": alerts.head(15)[
            ["transfer_id", "sender_account", "receiver_account", "score", "alert_level", TARGET_COLUMN]
        ].to_dict(orient="records"),
    }
    alerts.to_csv(PATHS.offline_alerts, index=False)
    write_json(PATHS.offline_alert_summary, summary)
    return alerts, summary


def decision_for_score(score: float, bands: dict[str, float] | None = None) -> str:
    bands = bands or DEFAULT_DECISION_BANDS
    if score >= bands["block"]:
        return "BLOCK"
    if score >= bands["review"]:
        return "REVIEW"
    if score >= bands["alert_only"]:
        return "ALERT_ONLY"
    return "ALLOW"


def apply_decision_engine(scored_frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    threshold_config = load_threshold_config()
    bands = threshold_config.get("decision_bands", DEFAULT_DECISION_BANDS)

    decisions = scored_frame.copy()
    decisions["decision"] = decisions["score"].map(lambda value: decision_for_score(value, bands))
    decisions["decision_reason"] = decisions.apply(lambda row: build_alert_reason(row.to_dict()), axis=1)
    decisions = decisions.sort_values("score", ascending=False).reset_index(drop=True)

    decisions.to_csv(PATHS.decision_all, index=False)
    decisions.loc[decisions["decision"] == "BLOCK"].to_csv(PATHS.decision_blocked, index=False)
    decisions.loc[decisions["decision"] == "REVIEW"].to_csv(PATHS.decision_review, index=False)
    decisions.loc[decisions["decision"] == "ALERT_ONLY"].to_csv(PATHS.decision_alert_only, index=False)

    summary = {
        "decision_counts": decisions["decision"].value_counts().to_dict(),
        "blocked_top5": decisions.loc[decisions["decision"] == "BLOCK"]
        .head(5)[["transfer_id", "score", "sender_account", "receiver_account"]]
        .to_dict(orient="records"),
        "review_top5": decisions.loc[decisions["decision"] == "REVIEW"]
        .head(5)[["transfer_id", "score", "sender_account", "receiver_account"]]
        .to_dict(orient="records"),
    }
    write_json(PATHS.decision_summary, summary)
    return decisions, summary


def score_single_event(feature_row: dict[str, Any]) -> float:
    model, columns = load_model_bundle()
    frame = pd.DataFrame([feature_row], columns=columns).fillna(0)
    raw_score = float(model.predict_proba(frame)[0, 1])
    return float(blend_risk_scores([raw_score], pd.DataFrame([feature_row]))[0])


def build_online_alert(event: TransferEvent, score: float, threshold: float) -> AlertRecord | None:
    if score < threshold:
        return None
    return AlertRecord(
        transfer_id=event.transfer_id,
        sender_account=event.sender_account,
        receiver_account=event.receiver_account,
        score=round(score, 6),
        threshold=round(threshold, 4),
        alert_level=build_alert_level(score),
        reason="online_score",
        event_time=event.event_time,
    )


def build_online_decision(event: TransferEvent, score: float) -> DecisionRecord:
    decision = decision_for_score(score)
    return DecisionRecord(
        transfer_id=event.transfer_id,
        sender_account=event.sender_account,
        receiver_account=event.receiver_account,
        score=round(score, 6),
        decision=decision,
        reason="online_score",
        event_time=event.event_time,
    )
