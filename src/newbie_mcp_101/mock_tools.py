"""Mock dataset generation utilities."""

import pandas as pd
from sklearn.datasets import make_classification, make_regression

from .utils import (
    SandboxViolationError,
    ensure_data_root,
    get_data_roots,
    safe_path,
    to_json_serialisable,
)


def generate_mock_data(
    out_path: str,
    task: str,
    n_samples: int = 200,
    n_features: int = 6,
    noise: float = 0.1,
    n_classes: int = 3,
    random_state: int = 42,
) -> dict:
    """Generate synthetic regression or classification data and save to CSV."""

    task_normalised = task.lower().strip()
    if task_normalised not in {"regression", "classification"}:
        return {
            "ok": False,
            "message": "Task must be 'regression' or 'classification'",
            "data": {},
            "resources": [],
        }

    if n_samples <= 0:
        return {
            "ok": False,
            "message": "n_samples must be positive",
            "data": {},
            "resources": [],
        }
    if n_features <= 0:
        return {
            "ok": False,
            "message": "n_features must be positive",
            "data": {},
            "resources": [],
        }

    ensure_data_root()
    sandbox_roots = get_data_roots()
    try:
        destination = safe_path(sandbox_roots, out_path)
    except SandboxViolationError as exc:
        return {"ok": False, "message": str(exc), "data": {}, "resources": []}

    destination.parent.mkdir(parents=True, exist_ok=True)

    informative = max(1, n_features // 2)

    if task_normalised == "regression":
        features, targets = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=informative,
            noise=noise,
            random_state=random_state,
        )
        target_name = "y"
        target_series = pd.Series(targets, name=target_name)
    else:
        features, targets = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=informative,
            n_redundant=0,
            n_repeated=0,
            n_classes=n_classes,
            random_state=random_state,
        )
        target_name = "label"
        # Convert numeric labels into human-readable strings for clarity.
        target_series = pd.Series(targets, name=target_name).map(
            lambda idx: f"class_{idx}"
        )

    feature_columns = {f"x{i + 1}": features[:, i] for i in range(n_features)}
    frame = pd.DataFrame(feature_columns)
    frame[target_name] = target_series
    frame.to_csv(destination, index=False)

    preview = to_json_serialisable(frame, max_rows=5)

    return {
        "ok": True,
        "message": f"Generated {task_normalised} dataset with {n_samples} samples",
        "data": {
            "path": str(destination),
            "shape": list(frame.shape),
            "columns": list(frame.columns),
            "preview": preview,
        },
        "resources": [str(destination)],
    }
