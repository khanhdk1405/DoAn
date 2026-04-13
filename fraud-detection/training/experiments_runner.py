from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.feature_engineering import TARGET_COLUMN, feature_columns
from fraud_detection.modeling import add_split_labels, split_frame
from fraud_detection.risk_score import blend_risk_scores
from fraud_detection.io_utils import write_json


def run_experiment(seed: int, n_iter: int = 8) -> dict[str, Any]:
    features = pd.read_csv(PATHS.features_csv)
    tagged = add_split_labels(features)
    splits = split_frame(tagged)
    columns = feature_columns(tagged)

    X_train = splits.train[columns]
    y_train = splits.train[TARGET_COLUMN]
    X_validation = splits.validation[columns]
    y_validation = splits.validation[TARGET_COLUMN]
    X_test = splits.test[columns]
    y_test = splits.test[TARGET_COLUMN]

    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, 16, 20, None],
        "min_samples_leaf": [1, 2, 3, 4],
        "max_features": ["sqrt", "log2", None],
    }

    base = RandomForestClassifier(class_weight="balanced_subsample", random_state=seed)
    rs = RandomizedSearchCV(base, param_dist, n_iter=n_iter, cv=3, scoring="f1", n_jobs=1, random_state=seed)

    start = time.time()
    rs.fit(X_train, y_train)
    duration = time.time() - start

    best = rs.best_estimator_
    best.set_params(n_jobs=-1)
    best.fit(pd.concat([X_train, X_validation], ignore_index=True), pd.concat([y_train, y_validation], ignore_index=True))

    test_scores = blend_risk_scores(best.predict_proba(X_test)[:, 1], splits.test)

    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    predictions = (test_scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    test_metrics = {
        "threshold": 0.5,
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_scores)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    out = {
        "seed": seed,
        "best_params": rs.best_params_,
        "test_metrics": test_metrics,
        "duration_seconds": round(duration, 2),
    }

    return out


def main(runs: int = 3) -> None:
    parser = argparse.ArgumentParser(description="Run randomized tuning experiments and append results to tuning_history.jsonl")
    parser.add_argument("--runs", type=int, default=runs, help="Number of experiment runs to execute")
    parser.add_argument("--n_iter", type=int, default=6, help="n_iter for RandomizedSearchCV per run")
    args = parser.parse_args()

    PATHS.models_dir.mkdir(parents=True, exist_ok=True)
    out_file = PATHS.models_dir / "tuning_history.jsonl"

    results = []
    for i in range(args.runs):
        seed = 42 + i
        print(f"Running experiment {i+1}/{args.runs} with seed={seed} (n_iter={args.n_iter})...", flush=True)
        res = run_experiment(seed, n_iter=args.n_iter)
        results.append(res)
        # append to file
        with out_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=True) + "\n")

    print(json.dumps({"runs": args.runs, "results": results}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main(runs=2)
