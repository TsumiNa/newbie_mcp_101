"""Integration tests covering the primary MCP tool helpers."""

import json
import time
from pathlib import Path

from newbie_mcp_101.analyze_tools import analyze_results
from newbie_mcp_101.io_tools import list_csv_files, read_csv, write_csv
from newbie_mcp_101.mock_tools import generate_mock_data
from newbie_mcp_101.train_tools import get_training_status, submit_training
from newbie_mcp_101.utils import get_data_roots, safe_path


def test_io_read_write_cycle(sandbox_root: Path) -> None:
    rows = [{"x1": 1, "x2": 2}, {"x1": 3, "x2": 4}]
    write_result = write_csv("runs/io_cycle.csv", rows)
    assert write_result["ok"]
    written_path = Path(write_result["data"]["path"])
    assert written_path.exists()

    read_result = read_csv("runs/io_cycle.csv", nrows=1)
    assert read_result["ok"]
    assert len(read_result["data"]["preview"]) == 1

    listing = list_csv_files()
    listed_paths = {item["path"] for item in listing["data"]["files"]}
    assert str(written_path) in listed_paths


def test_mock_data_generation_creates_file(sandbox_root: Path) -> None:
    result = generate_mock_data(
        out_path="mock/mock_regression.csv",
        task="regression",
        n_samples=32,
        n_features=4,
        noise=0.05,
        random_state=1,
    )
    assert result["ok"]
    generated = Path(result["data"]["path"])
    assert generated.exists()
    assert generated.stat().st_size > 0


def _wait_for_completion(task_id: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = get_training_status(task_id)
        job_status = status["data"]["status"]
        if job_status in {"done", "error", "cancelled"}:
            return status
        time.sleep(0.1)
    raise TimeoutError(
        f"Training task {task_id} did not finish within {timeout} seconds"
    )


def test_training_and_analysis_end_to_end(sandbox_root: Path) -> None:
    # Regression pipeline
    regression = generate_mock_data(
        out_path="train/regression.csv",
        task="regression",
        n_samples=48,
        n_features=4,
        noise=0.1,
        random_state=2,
    )
    assert regression["ok"]

    reg_submit = submit_training(
        file_path="train/regression.csv",
        task="regression",
        target="y",
        features=[f"x{i}" for i in range(1, 5)],
        test_size=0.25,
        random_state=42,
        n_estimators=10,
        max_depth=6,
    )
    assert reg_submit["ok"]
    reg_status = _wait_for_completion(reg_submit["data"]["task_id"], timeout=90)
    assert reg_status["data"]["status"] == "done"
    assert "r2" in reg_status["data"]["metrics"]

    reg_paths = reg_status["data"]["paths"]
    reg_analysis = analyze_results(
        results_csv_path=reg_paths["predictions"],
        model_meta_path=reg_paths["model_meta"],
    )
    assert reg_analysis["ok"]
    assert "![Regression scatter plot" in reg_analysis["data"]["report"]
    reg_fig = next(resource for resource in reg_analysis["resources"] if resource.endswith("analysis.png"))
    assert Path(reg_fig).is_absolute()
    assert reg_fig in reg_analysis["data"]["report"]
    for resource in reg_analysis["resources"]:
        assert Path(resource).exists()

    # Classification pipeline
    classification = generate_mock_data(
        out_path="train/classification.csv",
        task="classification",
        n_samples=90,
        n_features=6,
        n_classes=3,
        random_state=3,
    )
    assert classification["ok"]

    clf_submit = submit_training(
        file_path="train/classification.csv",
        task="classification",
        target="label",
        features=[f"x{i}" for i in range(1, 7)],
        test_size=0.3,
        random_state=7,
        n_estimators=10,
        max_depth=6,
    )
    assert clf_submit["ok"]
    clf_status = _wait_for_completion(clf_submit["data"]["task_id"], timeout=90)
    assert clf_status["data"]["status"] == "done"
    assert "accuracy" in clf_status["data"]["metrics"]

    clf_paths = clf_status["data"]["paths"]
    clf_analysis = analyze_results(
        results_csv_path=clf_paths["predictions"],
        model_meta_path=clf_paths["model_meta"],
    )
    assert clf_analysis["ok"]
    assert "![Classification confusion matrix" in clf_analysis["data"]["report"]
    assert clf_analysis["data"]["per_class_metrics"]
    clf_fig = next(resource for resource in clf_analysis["resources"] if resource.endswith("analysis.png"))
    assert Path(clf_fig).is_absolute()
    assert clf_fig in clf_analysis["data"]["report"]
    for resource in clf_analysis["resources"]:
        assert Path(resource).exists()

    # Ensure all artefacts stay within the configured sandbox roots.
    sandbox_roots = get_data_roots()
    for paths in (reg_paths, clf_paths):
        for item in paths.values():
            safe_path(sandbox_roots, item)


def test_analyze_results_rejects_outside_results_dir(sandbox_root: Path) -> None:
    predictions_path = sandbox_root / "predictions.csv"
    predictions_path.write_text("True,Test,Label\n1,1,train\n", encoding="utf-8")

    outside_dir = (sandbox_root.parent / "outside").resolve()
    meta_path = sandbox_root / "model_meta.json"
    meta = {
        "task": "regression",
        "dataset_path": str((sandbox_root / "dataset.csv").resolve()),
        "results_dir": str(outside_dir),
        "target": "y",
        "features": ["x1"],
        "model": {
            "type": "RandomForestRegressor",
            "n_estimators": 10,
            "max_depth": None,
        },
        "metrics": {"r2": 0.9},
        "split": {"test_size": 0.2, "random_state": 1},
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    result = analyze_results(
        results_csv_path=str(predictions_path),
        model_meta_path=str(meta_path),
    )

    assert not result["ok"]
    assert "escapes sandbox" in result["message"]
    assert result["resources"] == []
