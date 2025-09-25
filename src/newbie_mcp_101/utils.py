"""Utility helpers for the newbie_mcp_101 MCP server."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd

_PACKAGE_DIR = Path(__file__).resolve().parent
try:
    DEFAULT_DATA_ROOT = (_PACKAGE_DIR.parents[2] / "data").resolve()
except IndexError:  # Fallback when the package is not under ``src/``
    DEFAULT_DATA_ROOT = (_PACKAGE_DIR.parent / "data").resolve()

_DATA_ROOTS: tuple[Path, ...] = ()


class SandboxViolationError(ValueError):
    """Raised when a requested path escapes the configured sandbox root."""


def _coerce_roots(root: Path | Sequence[Path]) -> tuple[Path, ...]:
    """Normalise *root* into a tuple of resolved ``Path`` objects."""

    if isinstance(root, Path):
        roots: tuple[Path, ...] = (root.resolve(),)
    elif isinstance(root, (str, bytes)):
        roots = (Path(root).expanduser().resolve(),)
    elif isinstance(root, Sequence):
        if not root:
            raise SandboxViolationError("No sandbox roots configured")
        roots = tuple(Path(item).expanduser().resolve() for item in root)
    else:
        roots = (Path(root).expanduser().resolve(),)

    if not roots:
        raise SandboxViolationError("No sandbox roots configured")
    return roots


def safe_path(root: Path | Sequence[Path], user_path: str) -> Path:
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

    roots = _coerce_roots(root)
    candidate_input = Path(user_path)
    last_error: Exception | None = None

    for sandbox_root in roots:
        sandbox_root = sandbox_root.resolve()
        if candidate_input.is_absolute():
            candidate_resolved = candidate_input.resolve()
        else:
            candidate_resolved = (sandbox_root / candidate_input).resolve()

        try:
            candidate_resolved.relative_to(sandbox_root)
        except ValueError as exc:
            last_error = exc
            continue
        return candidate_resolved

    roots_str = ", ".join(str(root) for root in roots)
    raise SandboxViolationError(
        f"Path '{user_path}' escapes sandbox roots: {roots_str}"
    ) from last_error


def ensure_directory(path: Path) -> None:
    """Create *path* if missing; treat files and directories uniformly."""

    path.mkdir(parents=True, exist_ok=True)


def _normalise_roots(paths: Sequence[str | Path]) -> tuple[Path, ...]:
    """Resolve, normalise, and materialise sandbox roots."""

    if not paths:
        raise SandboxViolationError("At least one sandbox root is required")
    resolved = tuple(Path(path).expanduser().resolve() for path in paths)
    for candidate in resolved:
        ensure_directory(candidate)
    return resolved


def set_data_roots(paths: Sequence[str | Path]) -> tuple[Path, ...]:
    """Configure one or more sandbox roots for subsequent operations."""

    global _DATA_ROOTS
    _DATA_ROOTS = _normalise_roots(paths)
    return _DATA_ROOTS


def set_data_root(path: str | Path) -> Path:
    """Backward-compatible helper for configuring a single sandbox root."""

    return set_data_roots((path,))[0]


def get_data_roots() -> tuple[Path, ...]:
    """Return the configured sandbox roots (ensuring defaults exist)."""

    global _DATA_ROOTS
    if not _DATA_ROOTS:
        _DATA_ROOTS = _normalise_roots((DEFAULT_DATA_ROOT,))
    return _DATA_ROOTS


def get_data_root() -> Path:
    """Return the primary sandbox root."""

    return get_data_roots()[0]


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


def ensure_data_root(root: Path | Sequence[Path] | None = None) -> Path:
    """Ensure sandbox roots exist and return the primary root."""

    if root is None:
        roots = get_data_roots()
    else:
        if isinstance(root, Sequence) and not isinstance(root, (str, bytes)):
            roots = set_data_roots(root)
        else:
            roots = set_data_roots((root,))
    return roots[0]
