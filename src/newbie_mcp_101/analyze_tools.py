"""Result analysis and reporting utilities."""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .utils import SandboxViolationError, ensure_data_root, get_data_roots, safe_path

matplotlib.use("Agg")  # Always operate headless


def _regression_plot(predictions: pd.DataFrame, figure_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    labels = predictions["Label"].unique()
    for label in labels:
        subset = predictions[predictions["Label"] == label]
        ax.scatter(subset["True"], subset["Test"], label=label, alpha=0.7)

    all_values = pd.concat([predictions["True"], predictions["Test"]])
    min_val, max_val = all_values.min(), all_values.max()
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        color="black",
        linestyle="--",
        label="Ideal",
    )

    ax.set_xlabel("True value")
    ax.set_ylabel("Predicted value")
    ax.set_title("Regression: True vs Predicted")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)


def _classification_plot(
    predictions: pd.DataFrame, figure_path: Path, class_labels: List[str]
) -> Dict[str, Dict[str, float]]:
    test_subset = predictions[predictions["Label"] == "test"]
    y_true = test_subset["True"].astype(str).to_numpy()
    y_pred = test_subset["Test"].astype(str).to_numpy()

    if y_true.size == 0:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, "No test rows available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(figure_path)
        plt.close(fig)
        return {}

    cm = confusion_matrix(y_true, y_pred, labels=class_labels)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=range(len(class_labels)), yticks=range(len(class_labels)))
    ax.set_xticklabels(class_labels, rotation=45, ha="right")
    ax.set_yticklabels(class_labels)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title("Classification: Confusion Matrix (test split)")

    threshold = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_labels,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
        }
        for idx, label in enumerate(class_labels)
    }
    return per_class


def analyze_results(results_csv_path: str, model_meta_path: str) -> dict:
    """Create visual and textual summaries for a training run."""

    ensure_data_root()
    sandbox_roots = get_data_roots()
    try:
        csv_path = safe_path(sandbox_roots, results_csv_path)
        meta_path = safe_path(sandbox_roots, model_meta_path)
    except SandboxViolationError as exc:
        return {"ok": False, "message": str(exc), "data": {}, "resources": []}

    if not csv_path.exists() or not meta_path.exists():
        return {
            "ok": False,
            "message": "Results artefacts not found",
            "data": {},
            "resources": [],
        }

    predictions = pd.read_csv(csv_path)
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    results_dir_value = meta.get("results_dir")
    if results_dir_value:
        try:
            run_dir = safe_path(sandbox_roots, results_dir_value)
        except SandboxViolationError as exc:
            return {"ok": False, "message": str(exc), "data": {}, "resources": []}
    else:
        run_dir = csv_path.parent

    run_dir.mkdir(parents=True, exist_ok=True)
    figure_path = run_dir / "analysis.png"
    figure_path_abs = figure_path.resolve()
    report_path = run_dir / "report.md"

    report_lines = [
        "# Training Report",  # Title
        "",
        f"- **Dataset**: {meta.get('dataset_path')}",
        f"- **Task**: {meta.get('task')}",
        f"- **Target**: {meta.get('target')}",
        f"- **Features**: {', '.join(meta.get('features', []))}",
        f"- **Split**: test_size={meta.get('split', {}).get('test_size')} (random_state={meta.get('split', {}).get('random_state')})",
        f"- **Model**: {meta.get('model', {}).get('type')} (n_estimators={meta.get('model', {}).get('n_estimators')}, max_depth={meta.get('model', {}).get('max_depth')})",
        "",
    ]

    task = meta.get("task")

    if task == "regression":
        _regression_plot(predictions, figure_path)
        report_lines.extend([
            "",
            f"![Regression scatter plot showing predicted vs true values]({figure_path_abs})",
            "",
        ])
        metrics = meta.get("metrics", {})
        report_lines.append("## Key Metrics")
        for key in ["r2", "mae", "rmse"]:
            if key in metrics:
                report_lines.append(f"- {key.upper()}: {metrics[key]:.4f}")
        report_lines.extend(
            [
                "",
                "## Interpretation",
                "- Scatter clustering close to the dashed line indicates a well-calibrated regressor.",
                "- Large vertical spread suggests noise or missing descriptors; consider adding features or tuning hyperparameters.",
            ]
        )
        per_class_metrics = {}
    else:
        class_labels = sorted(
            set(predictions["True"].astype(str).unique()).union(
                set(predictions["Test"].astype(str).unique())
            )
        )
        per_class_metrics = _classification_plot(predictions, figure_path, class_labels)
        report_lines.extend([
            "",
            f"![Classification confusion matrix for test split]({figure_path_abs})",
            "",
        ])
        metrics = meta.get("metrics", {})
        report_lines.append("## Key Metrics")
        for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
            if key in metrics:
                report_lines.append(
                    f"- {key.replace('_', ' ').title()}: {metrics[key]:.4f}"
                )
        if per_class_metrics:
            report_lines.extend(["", "## Per-class Summary"])
            for label, values in per_class_metrics.items():
                report_lines.append(
                    f"- {label}: precision={values['precision']:.3f}, recall={values['recall']:.3f}, f1={values['f1']:.3f}"
                )
        report_lines.extend(
            [
                "",
                "## Interpretation",
                "- Inspect off-diagonal counts for misclassification patterns; repeated confusions indicate overlapping descriptors.",
                "- Macro-averaged scores amplify class imbalance effects; low values suggest collecting more minority-class examples.",
            ]
        )

    report_lines.extend(
        [
            "",
            "## Next Steps",
            "- Re-run training with additional features capturing structure or processing conditions.",
            "- Tune forest depth/estimators or evaluate gradient boosting for more expressive models.",
            "- Export artefacts to share with collaborators via MCP-friendly storage.",
        ]
    )

    report_content = "\n".join(report_lines)
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(report_content)

    resources = [str(report_path), str(figure_path)]

    return {
        "ok": True,
        "message": "Generated analysis artefacts",
        "data": {
            "report": report_content,
            "figure_path": str(figure_path),
            "model_meta": meta,
            "per_class_metrics": per_class_metrics,
        },
        "resources": resources,
    }
