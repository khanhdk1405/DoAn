from __future__ import annotations

from typing import Any

import pandas as pd

from .config import PATHS, ensure_directories
from .dataset import dataframe_to_events, load_or_create_dataset, split_history_live
from .feature_engineering import build_feature_frame
from .graph_store import LocalGraphStore
from .io_utils import read_json, write_json
from .modeling import add_split_labels, train_baselines, train_random_forest_model
from .risk_score import blend_risk_scores
from .scoring import (
    apply_decision_engine,
    build_online_alert,
    build_online_decision,
    create_alerts,
    load_threshold_config,
    score_feature_frame,
    score_single_event,
    load_model_bundle,
)
from .schema import TransferEvent
from .topic import LocalTopic


def _history_topic() -> LocalTopic:
    return LocalTopic(PATHS.history_topic, PATHS.history_offset)


def _live_topic() -> LocalTopic:
    return LocalTopic(PATHS.live_topic, PATHS.live_offset)


def _graph_store() -> LocalGraphStore:
    return LocalGraphStore(PATHS.graph_state)


def replay_history_dataset(force_regenerate: bool = False) -> dict[str, Any]:
    ensure_directories()
    dataset = load_or_create_dataset(force_regenerate=force_regenerate)
    history, _ = split_history_live(dataset)
    topic = _history_topic()
    topic.reset()
    published = topic.publish(event.to_record() for event in dataframe_to_events(history))
    return {"published_history_messages": published, "history_rows": int(len(history))}


def process_history_stream(reset_graph: bool = True) -> dict[str, Any]:
    topic = _history_topic()
    graph = _graph_store()
    if reset_graph:
        graph.reset()
    records = topic.consume_new(reset_offset=True)
    for payload in records:
        graph.ingest_transfer(TransferEvent.from_mapping(payload))
    return {"history_messages_processed": len(records)}


def extract_offline_features(force_regenerate: bool = False) -> pd.DataFrame:
    dataset = load_or_create_dataset(force_regenerate=force_regenerate)
    history, _ = split_history_live(dataset)
    features = add_split_labels(build_feature_frame(history))
    features.to_csv(PATHS.features_csv, index=False)
    return features


def run_training(features: pd.DataFrame | None = None) -> dict[str, Any]:
    features = features if features is not None else pd.read_csv(PATHS.features_csv)
    baseline_metrics = train_baselines(features)
    rf_summary = train_random_forest_model(features)
    return {
        "baseline_metrics": baseline_metrics,
        "random_forest": {
            "threshold": rf_summary["threshold"],
            "validation_metrics": rf_summary["validation_metrics"],
            "test_metrics": rf_summary["test_metrics"],
        },
    }


def run_alert_engine(features: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    features = features if features is not None else pd.read_csv(PATHS.features_csv)
    offline_test = features.loc[features["dataset_split"] == "test"].copy().reset_index(drop=True)
    scored, threshold = score_feature_frame(offline_test)
    scored.to_csv(PATHS.offline_scored, index=False)
    alerts, summary = create_alerts(scored, threshold)
    return scored, alerts, summary


def run_block_engine(scored_frame: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    if scored_frame is None:
        scored_frame = pd.read_csv(PATHS.offline_scored)
    return apply_decision_engine(scored_frame)


def publish_live_dataset(force_regenerate: bool = False) -> dict[str, Any]:
    dataset = load_or_create_dataset(force_regenerate=force_regenerate)
    _, live = split_history_live(dataset)
    topic = _live_topic()
    topic.reset()
    published = topic.publish(event.to_record() for event in dataframe_to_events(live))
    return {"published_live_messages": published, "live_rows": int(len(live))}


def run_online_scoring(max_messages: int | None = None, batch_size: int | str | None = 32) -> dict[str, Any]:
    """
    Run online scoring over the live topic with optional auto-batch calibration.

    - If `batch_size` is an integer, it will be used for batch predictions.
    - If `batch_size == 'auto'`, the pipeline will calibrate using a small sample
      and pick the fastest batch size among candidates.

    The function preserves sequential feature preview semantics (preview before ingest)
    and ingests each event immediately so graph state updates affect subsequent previews.
    """
    import time

    topic = _live_topic()
    graph = _graph_store()
    threshold = float(load_threshold_config()["best_threshold"])
    records = topic.consume_new(reset_offset=True)
    if max_messages is not None:
        records = records[:max_messages]

    results: list[dict[str, Any]] = []
    alert_count = 0
    decision_counts = {"ALLOW": 0, "ALERT_ONLY": 0, "REVIEW": 0, "BLOCK": 0}

    # caching model and feature columns for batch prediction
    model, model_columns = load_model_bundle()

    # Calibration: if requested, measure several candidate batch sizes on a small sample
    if batch_size == "auto":
        sample_n = min(64, len(records))
        if sample_n <= 1:
            batch_size = 1
        else:
            # preview features for sample without ingesting
            sample_payloads = records[:sample_n]
            sample_features = [graph.preview_features(TransferEvent.from_mapping(p)) for p in sample_payloads]
            df_sample = pd.DataFrame(sample_features, columns=model_columns).fillna(0)

            candidates = [8, 16, 32, 64, 128]
            candidates = [c for c in candidates if c <= max(1, sample_n)]
            best_bs = candidates[0]
            best_time_per_record = float("inf")

            for c in candidates:
                start = time.time()
                # do a single predict pass chunked by c
                for i in range(0, sample_n, c):
                    chunk = df_sample.iloc[i : i + c][model_columns]
                    raw = model.predict_proba(chunk)[:, 1]
                    _ = blend_risk_scores(raw, chunk)
                elapsed = time.time() - start
                tpr = elapsed / sample_n
                if tpr < best_time_per_record:
                    best_time_per_record = tpr
                    best_bs = c

            batch_size = best_bs

    # default fallback
    if batch_size is None:
        batch_size = 32

    events_batch: list[TransferEvent] = []
    feature_rows: list[dict[str, Any]] = []

    def flush_batch() -> None:
        nonlocal events_batch, feature_rows, results, alert_count, decision_counts
        if not feature_rows:
            return
        df = pd.DataFrame(feature_rows, columns=model_columns).fillna(0)
        raw_scores = model.predict_proba(df[model_columns])[:, 1]
        scores = blend_risk_scores(raw_scores, df)

        for ev, sc in zip(events_batch, scores):
            alert = build_online_alert(ev, float(sc), threshold)
            decision = build_online_decision(ev, float(sc))
            if alert is not None:
                alert_count += 1
                graph.record_alert(alert)
            graph.record_decision(decision)
            decision_counts[decision.decision] += 1
            results.append(
                {
                    "transfer_id": ev.transfer_id,
                    "sender_account": ev.sender_account,
                    "receiver_account": ev.receiver_account,
                    "score": round(float(sc), 6),
                    "decision": decision.decision,
                    "alerted": alert is not None,
                    "event_time": ev.event_time,
                }
            )

        events_batch = []
        feature_rows = []

    for payload in records:
        event = TransferEvent.from_mapping(payload)
        # preview features based on current graph state (pre-ingest for this event)
        feature_row = graph.preview_features(event)
        # ingest now so subsequent preview_features see updated graph
        graph.ingest_transfer(event)

        events_batch.append(event)
        feature_rows.append(feature_row)

        if batch_size is not None and len(feature_rows) >= int(batch_size):
            flush_batch()

    # flush any remaining items
    flush_batch()

    summary = {
        "processed_live_messages": len(records),
        "alert_count": alert_count,
        "decision_counts": decision_counts,
        "latest_results": results[-25:],
    }
    write_json(PATHS.online_results, summary)
    return summary


def run_end_to_end(force_regenerate: bool = False, live_messages: int | None = 250) -> dict[str, Any]:
    history_replay = replay_history_dataset(force_regenerate=force_regenerate)
    history_stream = process_history_stream(reset_graph=True)
    features = extract_offline_features(force_regenerate=force_regenerate)
    training = run_training(features)
    scored, alerts, alert_summary = run_alert_engine(features)
    decisions, decision_summary = run_block_engine(scored)
    live_publish = publish_live_dataset(force_regenerate=force_regenerate)
    online = run_online_scoring(max_messages=live_messages)

    summary = {
        "history_replay": history_replay,
        "history_stream": history_stream,
        "feature_rows": int(len(features)),
        "training": training,
        "offline_alerts": alert_summary,
        "offline_decisions": decision_summary,
        "live_publish": live_publish,
        "online": online,
        "graph_snapshot": {
            "transfer_count": len(_graph_store().snapshot()["transfers"]),
            "alert_count": len(_graph_store().snapshot()["alerts"]),
            "decision_count": len(_graph_store().snapshot()["decisions"]),
        },
    }
    write_json(PATHS.pipeline_summary, summary)
    return summary


def load_dashboard_context() -> dict[str, Any]:
    ensure_directories()
    graph = _graph_store().snapshot()
    pipeline_summary = read_json(PATHS.pipeline_summary, {})
    baseline_metrics = read_json(PATHS.baseline_metrics, {})
    model_metrics = read_json(PATHS.metrics_predictions, {})
    alert_summary = read_json(PATHS.offline_alert_summary, {})
    decision_summary = read_json(PATHS.decision_summary, {})
    online_summary = read_json(PATHS.online_results, {})

    scored = pd.read_csv(PATHS.offline_scored) if PATHS.offline_scored.exists() else pd.DataFrame()
    decisions = pd.read_csv(PATHS.decision_all) if PATHS.decision_all.exists() else pd.DataFrame()
    feature_importance = (
        pd.read_csv(PATHS.feature_importance) if PATHS.feature_importance.exists() else pd.DataFrame()
    )

    return {
        "graph": graph,
        "pipeline_summary": pipeline_summary,
        "baseline_metrics": baseline_metrics,
        "model_metrics": model_metrics,
        "alert_summary": alert_summary,
        "decision_summary": decision_summary,
        "online_summary": online_summary,
        "offline_scored": scored,
        "decisions": decisions,
        "feature_importance": feature_importance,
    }
