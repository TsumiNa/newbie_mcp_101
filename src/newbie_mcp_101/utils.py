"""Utility helpers for the newbie_mcp_101 MCP server."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd

DEFAULT_DATA_ROOT = Path("data")
_DATA_ROOT = DEFAULT_DATA_ROOT.resolve()


class SandboxViolationError(ValueError):
    """Raised when a requested path escapes the configured sandbox root."""


def safe_path(root: Path, user_path: str) -> Path:
    """Resolve *user_path* against *root* and ensure it remains inside the sandbox.

    Parameters
    ----------
    root:
        Root directory that defines the sandbox boundary.
    user_path:
        User-supplied relative or absolute path.

    Returns
    -------
    Path
        Normalised, absolute path confined to the sandbox.

    Raises
    ------
    SandboxViolationError
        If the resolved path is outside of ``root``.
    """

    if not user_path:
        raise SandboxViolationError("Empty path is not allowed")

    root_resolved = root.resolve()
    candidate = Path(user_path)
    if not candidate.is_absolute():
        candidate = (root_resolved / candidate).resolve()
    else:
        candidate = candidate.resolve()

    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:  # candidate is outside the sandbox
        raise SandboxViolationError(
            f"Path '{user_path}' escapes sandbox rooted at '{root_resolved}'"
        ) from exc

    return candidate
def ensure_directory(path: Path) -> None:
    """Create *path* if missing; treat files and directories uniformly."""

    path.mkdir(parents=True, exist_ok=True)


def set_data_root(path: str | Path) -> Path:
    """Update the sandbox root directory used across the project."""

    global _DATA_ROOT
    candidate = Path(path).expanduser().resolve()
    ensure_directory(candidate)
    _DATA_ROOT = candidate
    return _DATA_ROOT


def get_data_root() -> Path:
    """Return the currently configured sandbox root directory."""

    return _DATA_ROOT


def normalise_records(rows: Sequence[dict]) -> pd.DataFrame:
    """Convert an iterable of row dictionaries into a DataFrame.

    Missing keys are filled with ``None`` so pandas infers appropriate dtypes.
    """

    if not isinstance(rows, Sequence):
        rows = list(rows)
    if not rows:
        return pd.DataFrame()
    all_keys: List[str] = sorted({key for row in rows for key in row.keys()})
    normalised = (
        {key: row.get(key) for key in all_keys}
        for row in rows
    )
    return pd.DataFrame(normalised, columns=all_keys)


@dataclass(frozen=True)
class FeatureTypes:
    """Container describing which features are numeric or categorical."""

    numeric: List[str]
    categorical: List[str]


def detect_feature_types(frame: pd.DataFrame, features: Iterable[str]) -> FeatureTypes:
    """Split *features* into numeric and categorical lists based on dtypes."""

    numeric: List[str] = []
    categorical: List[str] = []
    for col in features:
        if pd.api.types.is_numeric_dtype(frame[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return FeatureTypes(numeric=numeric, categorical=categorical)


def to_json_serialisable(data: pd.DataFrame, max_rows: int | None = None) -> list[dict]:
    """Convert a DataFrame to a list of JSON-serialisable row dicts."""

    if max_rows is not None:
        data = data.head(max_rows)
    return data.to_dict(orient="records")


def ensure_data_root(root: Path | None = None) -> Path:
    """Ensure the sandbox root directory exists and return it."""

    update_global = root is None
    if root is None:
        root = get_data_root()
    ensure_directory(root)
    resolved = Path(root).resolve()
    if update_global:
        set_data_root(resolved)
    return resolved
