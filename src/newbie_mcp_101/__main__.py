"""FastMCP stdio server exposing data, training, and analysis tools."""

import argparse
from typing import Sequence

from fastmcp import FastMCP

from .analyze_tools import analyze_results as _analyze_results
from .io_tools import list_csv_files as _list_csv_files
from .io_tools import read_csv as _read_csv
from .io_tools import write_csv as _write_csv
from .mock_tools import generate_mock_data as _generate_mock_data
from .train_tools import (
    cancel_training as _cancel_training,
    get_training_status as _get_training_status,
    submit_training as _submit_training,
)
from .utils import DEFAULT_DATA_ROOT, ensure_data_root, set_data_roots

mcp = FastMCP("newbie_mcp_101")

@mcp.tool()
def list_csv_files(base_dir: str = "data") -> dict:
    """List CSV files available under the sandboxed ``data/`` directory."""

    return _list_csv_files(base_dir=base_dir)


@mcp.tool()
def read_csv(file_path: str, nrows: int | None = 20) -> dict:
    """Preview a CSV file (up to ``nrows``) from the sandbox."""

    return _read_csv(file_path=file_path, nrows=nrows)


@mcp.tool()
def write_csv(file_path: str, rows: list[dict]) -> dict:
    """Write or overwrite a CSV within the sandbox using provided row records."""

    return _write_csv(file_path=file_path, rows=rows)


@mcp.tool()
def generate_mock_data(
    out_path: str,
    task: str,
    n_samples: int = 200,
    n_features: int = 6,
    noise: float = 0.1,
    n_classes: int = 3,
    random_state: int = 42,
) -> dict:
    """Create synthetic regression or classification data under ``data/``."""

    return _generate_mock_data(
        out_path=out_path,
        task=task,
        n_samples=n_samples,
        n_features=n_features,
        noise=noise,
        n_classes=n_classes,
        random_state=random_state,
    )


@mcp.tool()
def submit_training(
    file_path: str,
    task: str,
    target: str,
    features: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
    results_dir_name: str = "results",
    n_estimators: int = 200,
    max_depth: int | None = None,
) -> dict:
    """Launch a background Random Forest training job."""

    return _submit_training(
        file_path=file_path,
        task=task,
        target=target,
        features=features,
        test_size=test_size,
        random_state=random_state,
        results_dir_name=results_dir_name,
        n_estimators=n_estimators,
        max_depth=max_depth,
    )


@mcp.tool()
def get_training_status(task_id: str) -> dict:
    """Poll a background training job for status and artefact locations."""

    return _get_training_status(task_id=task_id)


@mcp.tool()
def cancel_training(task_id: str) -> dict:
    """Attempt to cancel a submitted training job."""

    return _cancel_training(task_id=task_id)


@mcp.tool()
def analyze_results(results_csv_path: str, model_meta_path: str) -> dict:
    """Generate plots and a Markdown report for a completed training run."""

    return _analyze_results(results_csv_path=results_csv_path, model_meta_path=model_meta_path)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the FastMCP stdio server."""

    parser = argparse.ArgumentParser(
        prog="newbie_mcp_101",
        description="Start the newbie_mcp_101 FastMCP stdio server.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="start",
        choices=["start"],
        help="Action to perform (only 'start' is supported).",
    )
    parser.add_argument(
        "-w",
        "--workdir",
        "--workdirs",
        dest="workdirs",
        action="extend",
        nargs="+",
        help="One or more directories to use as sandbox roots (may repeat).",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    workdirs = args.workdirs if args.workdirs else [DEFAULT_DATA_ROOT]
    set_data_roots(workdirs)
    ensure_data_root()
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
