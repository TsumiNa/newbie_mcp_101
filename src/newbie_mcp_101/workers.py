"""Background worker functions executed in child processes."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from .utils import detect_feature_types


@dataclass
class TrainingJob:
    """Dataclass to hold training parameters for serialization clarity."""

    csv_path: str
    task: str
    target: str
    features: List[str]
    test_size: float
    random_state: int
    n_estimators: int
    max_depth: int | None
    results_dir: str
    task_id: str


def _make_encoder() -> OneHotEncoder:
    """Return a OneHotEncoder compatible with recent scikit-learn versions."""

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - legacy fallback
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _build_pipeline(task: str, numeric: List[str], categorical: List[str], n_estimators: int, max_depth: int | None, random_state: int) -> Pipeline:
    """Create the preprocessing + estimator pipeline."""

    transformers = []
    if categorical:
        transformers.append(("categorical", _make_encoder(), categorical))
    if numeric:
        transformers.append(("numeric", "passthrough", numeric))

    preprocessor = ColumnTransformer(transformers=transformers)

    if task == "regression":
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
    else:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def _compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def run_training_job(job: TrainingJob) -> Dict[str, Dict[str, str]]:
    """Train a Random Forest model and persist artefacts.

    Rows with missing values in the requested feature or target columns are
    dropped prior to training so the model receives clean input.
    """

    csv_path = Path(job.csv_path).resolve()
    results_dir = Path(job.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(csv_path)

    missing_columns = [col for col in [job.target, *job.features] if col not in frame.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    before_drop = frame.shape[0]
    frame = frame.dropna(subset=[job.target, *job.features])

    X = frame[job.features]
    y = frame[job.target]

    label_encoder: LabelEncoder | None = None
    if job.task == "classification":
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index)

    feature_types = detect_feature_types(X, job.features)

    pipeline = _build_pipeline(
        task=job.task,
        numeric=feature_types.numeric,
        categorical=feature_types.categorical,
        n_estimators=job.n_estimators,
        max_depth=job.max_depth,
        random_state=job.random_state,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=job.test_size,
        random_state=job.random_state,
        stratify=y if job.task == "classification" else None,
    )

    pipeline.fit(X_train, y_train)

    train_preds = pipeline.predict(X_train)
    test_preds = pipeline.predict(X_test)

    if job.task == "classification" and label_encoder is not None:
        train_preds_decoded = label_encoder.inverse_transform(train_preds.astype(int))
        test_preds_decoded = label_encoder.inverse_transform(test_preds.astype(int))
        y_train_decoded = label_encoder.inverse_transform(y_train.astype(int))
        y_test_decoded = label_encoder.inverse_transform(y_test.astype(int))
        metrics = _compute_classification_metrics(y_test, test_preds)
    else:
        train_preds_decoded = train_preds
        test_preds_decoded = test_preds
        y_train_decoded = y_train
        y_test_decoded = y_test
        metrics = _compute_regression_metrics(y_test, test_preds)

    predictions_frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "True": y_train_decoded,
                    "Test": train_preds_decoded,
                    "Label": "train",
                }
            ),
            pd.DataFrame(
                {
                    "True": y_test_decoded,
                    "Test": test_preds_decoded,
                    "Label": "test",
                }
            ),
        ],
        ignore_index=True,
    )

    run_dir = results_dir / f"run_{job.task_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = run_dir / "predictions.csv"
    predictions_frame.to_csv(predictions_path, index=False)

    model_meta = {
        "task": job.task,
        "task_id": job.task_id,
        "dataset_path": str(csv_path),
        "results_dir": str(run_dir),
        "target": job.target,
        "features": job.features,
        "split": {
            "test_size": job.test_size,
            "random_state": job.random_state,
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
        },
        "model": {
            "type": pipeline.named_steps["model"].__class__.__name__,
            "n_estimators": job.n_estimators,
            "max_depth": job.max_depth,
            "random_state": job.random_state,
        },
        "metrics": metrics,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dropped_rows": int(before_drop - frame.shape[0]),
    }

    if job.task == "classification" and label_encoder is not None:
        model_meta["label_mapping"] = {
            int(idx): str(label)
            for idx, label in enumerate(label_encoder.classes_)
        }

    meta_path = run_dir / "model_meta.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(model_meta, handle, indent=2)

    return {
        "metrics": metrics,
        "paths": {
            "predictions": str(predictions_path),
            "model_meta": str(meta_path),
            "results_dir": str(run_dir),
        },
    }
