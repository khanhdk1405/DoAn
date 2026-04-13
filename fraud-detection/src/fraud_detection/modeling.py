from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import PATHS
from .feature_engineering import TARGET_COLUMN, feature_columns
from .io_utils import write_json
from .risk_score import blend_risk_scores


@dataclass(slots=True)
class DatasetSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def add_split_labels(frame: pd.DataFrame, train_ratio: float = 0.7, validation_ratio: float = 0.15) -> pd.DataFrame:
    tagged = frame.sort_values(["event_time", "transfer_id"]).reset_index(drop=True).copy()
    total = len(tagged)
    train_end = int(total * train_ratio)
    validation_end = int(total * (train_ratio + validation_ratio))

    tagged["dataset_split"] = "test"
    tagged.loc[: train_end - 1, "dataset_split"] = "train"
    tagged.loc[train_end: validation_end - 1, "dataset_split"] = "validation"
    return tagged


def split_frame(frame: pd.DataFrame) -> DatasetSplits:
    if "dataset_split" not in frame.columns:
        frame = add_split_labels(frame)
    return DatasetSplits(
        train=frame.loc[frame["dataset_split"] == "train"].copy(),
        validation=frame.loc[frame["dataset_split"] == "validation"].copy(),
        test=frame.loc[frame["dataset_split"] == "test"].copy(),
    )


def _metric_bundle(y_true: pd.Series, scores: pd.Series, threshold: float) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def select_best_threshold(y_true: pd.Series, scores: pd.Series) -> tuple[float, dict[str, Any]]:
    best_threshold = 0.5
    best_metrics: dict[str, Any] | None = None
    best_rank = (-1.0, -1.0)

    for threshold in [value / 100 for value in range(50, 96)]:
        metrics = _metric_bundle(y_true, scores, threshold)
        rank = (metrics["f1"], metrics["pr_auc"])
        if rank > best_rank:
            best_rank = rank
            best_threshold = threshold
            best_metrics = metrics

    assert best_metrics is not None
    return best_threshold, best_metrics


def train_baselines(frame: pd.DataFrame) -> dict[str, Any]:
    tagged = add_split_labels(frame)
    splits = split_frame(tagged)
    columns = feature_columns(tagged)
    X_train = splits.train[columns]
    y_train = splits.train[TARGET_COLUMN]
    X_validation = splits.validation[columns]
    y_validation = splits.validation[TARGET_COLUMN]

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=3000,
            solver="liblinear",
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=42,
        ),
    }

    baseline_metrics: dict[str, Any] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        scores = blend_risk_scores(model.predict_proba(X_validation)[:, 1], splits.validation)
        baseline_metrics[name] = _metric_bundle(y_validation, pd.Series(scores), 0.5)

    write_json(PATHS.baseline_metrics, baseline_metrics)
    return baseline_metrics


def train_random_forest_model(frame: pd.DataFrame) -> dict[str, Any]:
    tagged = add_split_labels(frame)
    splits = split_frame(tagged)
    columns = feature_columns(tagged)

    X_train = splits.train[columns]
    y_train = splits.train[TARGET_COLUMN]
    X_validation = splits.validation[columns]
    y_validation = splits.validation[TARGET_COLUMN]
    X_test = splits.test[columns]
    y_test = splits.test[TARGET_COLUMN]

    candidates = [
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2},
        {"n_estimators": 350, "max_depth": 12, "min_samples_leaf": 1},
    ]

    best_model: RandomForestClassifier | None = None
    best_params: dict[str, Any] | None = None
    best_threshold = 0.5
    best_validation_metrics: dict[str, Any] | None = None
    best_rank = (-1.0, -1.0)

    for params in candidates:
        model = RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
            **params,
        )
        model.fit(X_train, y_train)
        validation_scores = blend_risk_scores(model.predict_proba(X_validation)[:, 1], splits.validation)
        threshold, metrics = select_best_threshold(y_validation, validation_scores)
        rank = (metrics["f1"], metrics["pr_auc"])
        if rank > best_rank:
            best_rank = rank
            best_model = model
            best_params = params
            best_threshold = threshold
            best_validation_metrics = metrics

    assert best_model is not None and best_params is not None and best_validation_metrics is not None

    decision_bands = {
        "alert_only": round(max(best_threshold, 0.65), 2),
        "review": round(max(best_threshold + 0.12, 0.78), 2),
        "block": round(max(best_threshold + 0.27, 0.92), 2),
    }

    final_model = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
        **best_params,
    )
    X_train_val = pd.concat([X_train, X_validation], ignore_index=True)
    y_train_val = pd.concat([y_train, y_validation], ignore_index=True)
    final_model.fit(X_train_val, y_train_val)

    test_scores = blend_risk_scores(final_model.predict_proba(X_test)[:, 1], splits.test)
    test_metrics = _metric_bundle(y_test, test_scores, best_threshold)

    scored_test = splits.test[
        ["transfer_id", "event_time", "sender_account", "receiver_account", TARGET_COLUMN, "dataset_split"]
    ].copy()
    scored_test["score"] = test_scores.round(6)
    scored_test["predicted_label"] = (test_scores >= best_threshold).astype(int)

    feature_importance = pd.DataFrame(
        {
            "feature": columns,
            "importance": final_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    joblib.dump({"model": final_model, "features": columns}, PATHS.model_bundle)
    write_json(
        PATHS.threshold_file,
        {
            "best_threshold": round(float(best_threshold), 4),
            "selection_metric": "max_f1_then_pr_auc",
            "validation_metrics": best_validation_metrics,
            "decision_bands": decision_bands,
        },
    )
    write_json(
        PATHS.metrics_predictions,
        {
            "selected_params": best_params,
            "validation_metrics": best_validation_metrics,
            "test_metrics": test_metrics,
            "test_sample_predictions": scored_test.head(25).to_dict(orient="records"),
        },
    )
    feature_importance.to_csv(PATHS.feature_importance, index=False)

    return {
        "model_path": str(PATHS.model_bundle),
        "threshold": best_threshold,
        "validation_metrics": best_validation_metrics,
        "test_metrics": test_metrics,
        "feature_importance_path": str(PATHS.feature_importance),
        "scored_test": scored_test,
    }
