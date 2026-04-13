from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_detection.config import PATHS
from fraud_detection.feature_engineering import TARGET_COLUMN, feature_columns
from fraud_detection.modeling import add_split_labels, split_frame
from fraud_detection.risk_score import blend_risk_scores
from fraud_detection.io_utils import write_json


def main() -> None:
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

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [8, 12],
        "min_samples_leaf": [1, 2],
    }

    base = RandomForestClassifier(class_weight="balanced_subsample", random_state=42, n_jobs=1)
    gs = GridSearchCV(base, param_grid, cv=3, scoring="f1", n_jobs=1)
    gs.fit(X_train, y_train)

    best = gs.best_estimator_
    best_params = gs.best_params_

    # retrain on train + validation
    X_train_val = pd.concat([X_train, X_validation], ignore_index=True)
    y_train_val = pd.concat([y_train, y_validation], ignore_index=True)
    best.fit(X_train_val, y_train_val)

    test_scores = blend_risk_scores(best.predict_proba(X_test)[:, 1], splits.test)

    # compute test metrics
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    best_threshold = 0.5
    predictions = (test_scores >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    test_metrics = {
        "threshold": round(float(best_threshold), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_scores)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    out_model_path = PATHS.models_dir / "random_forest_tuned.joblib"
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best, "features": columns}, out_model_path)

    # write metrics alongside existing predictions file (will overwrite)
    write_json(PATHS.metrics_predictions, {"tuned_model": best_params, "test_metrics": test_metrics})

    printable = {"model_path": str(out_model_path), "best_params": best_params, "test_metrics": test_metrics}
    print(json.dumps(printable, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
