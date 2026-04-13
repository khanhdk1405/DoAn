from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelinePaths:
    root: Path = ROOT_DIR
    data_dir: Path = ROOT_DIR / "data"
    raw_dir: Path = ROOT_DIR / "data" / "raw"
    topics_dir: Path = ROOT_DIR / "data" / "topics"
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    features_dir: Path = ROOT_DIR / "artifacts" / "features"
    models_dir: Path = ROOT_DIR / "artifacts" / "models"
    reports_dir: Path = ROOT_DIR / "artifacts" / "reports"
    scoring_dir: Path = ROOT_DIR / "artifacts" / "scoring"
    decision_dir: Path = ROOT_DIR / "artifacts" / "decision"
    graph_dir: Path = ROOT_DIR / "artifacts" / "graph"
    raw_dataset: Path = ROOT_DIR / "data" / "raw" / "ibm_aml_demo.csv"
    history_topic: Path = ROOT_DIR / "data" / "topics" / "ibm-aml-transfers.ndjson"
    live_topic: Path = ROOT_DIR / "data" / "topics" / "ibm-aml-transfers-live.ndjson"
    history_offset: Path = ROOT_DIR / "data" / "topics" / "ibm-aml-transfers.offset"
    live_offset: Path = ROOT_DIR / "data" / "topics" / "ibm-aml-transfers-live.offset"
    features_csv: Path = ROOT_DIR / "artifacts" / "features" / "features_50000.csv"
    baseline_metrics: Path = ROOT_DIR / "artifacts" / "models" / "baseline_metrics.json"
    model_bundle: Path = ROOT_DIR / "artifacts" / "models" / "random_forest.joblib"
    threshold_file: Path = ROOT_DIR / "artifacts" / "models" / "best_threshold.json"
    metrics_predictions: Path = ROOT_DIR / "artifacts" / "models" / "metrics_predictions.json"
    feature_importance: Path = ROOT_DIR / "artifacts" / "models" / "feature_importance.csv"
    offline_scored: Path = ROOT_DIR / "artifacts" / "scoring" / "all_scored.csv"
    offline_alerts: Path = ROOT_DIR / "artifacts" / "scoring" / "alerts_only.csv"
    offline_alert_summary: Path = ROOT_DIR / "artifacts" / "scoring" / "alert_summary.json"
    decision_all: Path = ROOT_DIR / "artifacts" / "decision" / "all_decisions.csv"
    decision_blocked: Path = ROOT_DIR / "artifacts" / "decision" / "blocked_transactions.csv"
    decision_review: Path = ROOT_DIR / "artifacts" / "decision" / "review_transactions.csv"
    decision_alert_only: Path = ROOT_DIR / "artifacts" / "decision" / "alert_only_transactions.csv"
    decision_summary: Path = ROOT_DIR / "artifacts" / "decision" / "decision_summary.json"
    graph_state: Path = ROOT_DIR / "artifacts" / "graph" / "graph_state.json"
    online_results: Path = ROOT_DIR / "artifacts" / "reports" / "online_results.json"
    pipeline_summary: Path = ROOT_DIR / "artifacts" / "reports" / "pipeline_summary.json"


PATHS = PipelinePaths()

DEFAULT_ALERT_THRESHOLD = 0.78
DEFAULT_DECISION_BANDS = {
    "block": 0.92,
    "review": 0.78,
    "alert_only": 0.65,
}


def ensure_directories() -> None:
    for directory in (
        PATHS.data_dir,
        PATHS.raw_dir,
        PATHS.topics_dir,
        PATHS.artifacts_dir,
        PATHS.features_dir,
        PATHS.models_dir,
        PATHS.reports_dir,
        PATHS.scoring_dir,
        PATHS.decision_dir,
        PATHS.graph_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
