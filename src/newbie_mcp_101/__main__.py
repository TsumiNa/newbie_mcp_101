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
    """List sandbox CSV files.

    Parameters
    ----------
    base_dir:
        Relative directory within the configured sandbox roots. The default
        ``"data"`` enumerates the root created alongside the package.

    Returns
    -------
    dict
        JSON-serialisable payload describing discovered CSVs and their sizes.
    """

    return _list_csv_files(base_dir=base_dir)


@mcp.tool()
def read_csv(file_path: str, nrows: int | None = 20) -> dict:
    """Preview a sandbox CSV file.

    Parameters
    ----------
    file_path:
        Relative or absolute path to a CSV confined within the sandbox.
    nrows:
        Maximum number of rows to include in the response preview. ``None``
        disables the cap.

    Returns
    -------
    dict
        Row preview, schema metadata, and basic statistics for the file.
    """

    return _read_csv(file_path=file_path, nrows=nrows)


@mcp.tool()
def write_csv(file_path: str, rows: list[dict]) -> dict:
    """Persist tabular records as a CSV in the sandbox.

    Parameters
    ----------
    file_path:
        Destination path inside the sandbox. Missing parent directories are
        created automatically.
    rows:
        Sequence of dictionaries representing table rows. Keys become column
        headers and missing keys are padded with ``None``.

    Returns
    -------
    dict
        Confirmation message, resolved output path, and inferred schema.
    """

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
    """Create mock regression or classification datasets.

    Parameters
    ----------
    out_path:
        Output CSV path within the sandbox.
    task:
        Either ``"regression"`` or ``"classification"``; selects the problem
        type and column naming convention.
    n_samples, n_features, noise, n_classes, random_state:
        Generator parameters mirroring their scikit-learn counterparts.

    Returns
    -------
    dict
        Absolute path to the generated dataset, row/column counts, and preview.
    """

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
    """Launch a background Random Forest training job against a CSV dataset.

    Parameters
    ----------
    file_path:
        CSV containing feature columns and a target, located in the sandbox.
    task:
        ``"regression"`` or ``"classification"``; determines metrics and
        model selection.
    target, features:
        Column names to use as the prediction target and feature matrix.
    test_size, random_state:
        Train/test split controls forwarded to scikit-learn.
    results_dir_name:
        Subdirectory (relative to the dataset) for storing artefacts.
    n_estimators, max_depth:
        Random Forest hyperparameters.

    Returns
    -------
    dict
        Task identifier, initial status, and a short summary of configured
        options.
    """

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
    """Poll a submitted training job for status updates.

    Parameters
    ----------
    task_id:
        Identifier returned by :func:`submit_training`.

    Returns
    -------
    dict
        Current job status, optional progress data, and artefact paths.
    """

    return _get_training_status(task_id=task_id)


@mcp.tool()
def cancel_training(task_id: str) -> dict:
    """Attempt to cancel a submitted training job.

    Parameters
    ----------
    task_id:
        Identifier returned by :func:`submit_training`.

    Returns
    -------
    dict
        Cancellation outcome and current state of the background task.
    """

    return _cancel_training(task_id=task_id)


@mcp.tool()
def analyze_results(results_csv_path: str, model_meta_path: str) -> dict:
    """Generate plots and a Markdown report for a completed training run.

    Parameters
    ----------
    results_csv_path:
        Path to ``predictions.csv`` produced by :func:`submit_training`.
    model_meta_path:
        Path to the corresponding ``model_meta.json``.

    Returns
    -------
    dict
        Report markdown, figure location, and derived metrics.
    """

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
        "workdirs",
        nargs="*",
        metavar="DIR",
        help=(
            "Optional sandbox directories to initialise when starting the "
            "server. Provide multiple values to allow access to several "
            "datasets."),
    )
    parser.add_argument(
        "-w",
        "--workdir",
        dest="workdir_flags",
        action="extend",
        nargs="+",
        metavar="DIR",
        help="Additional sandbox directories (flag form).",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    aggregated_roots: list[str] = []
    if args.workdir_flags:
        aggregated_roots.extend(args.workdir_flags)
    if args.workdirs:
        aggregated_roots.extend(args.workdirs)

    workdirs = aggregated_roots or [DEFAULT_DATA_ROOT]
    set_data_roots(workdirs)
    ensure_data_root()
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
