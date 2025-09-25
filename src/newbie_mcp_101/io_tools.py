"""CSV management tools exposed via FastMCP."""

from pathlib import Path
from typing import List, Sequence

import pandas as pd

from .utils import (
    SandboxViolationError,
    ensure_data_root,
    get_data_roots,
    normalise_records,
    safe_path,
    to_json_serialisable,
)


def _resolve_base_dir(base_dir: str) -> Path:
    """Resolve *base_dir* inside the sandbox root."""

    ensure_data_root()
    roots = get_data_roots()
    candidate = base_dir.strip() or "."
    primary_root = roots[0]
    root_name = primary_root.name
    if candidate in {".", root_name, "data", str(primary_root), "./" + root_name}:
        candidate = "."
    try:
        return safe_path(roots, candidate)
    except SandboxViolationError:
        # Allow absolute paths that are already nested under the root
        return safe_path(roots, str(Path(candidate)))


def list_csv_files(base_dir: str = "data") -> dict:
    """List CSV files beneath the sandboxed ``data/`` directory."""

    target_dir = _resolve_base_dir(base_dir)
    files: List[dict] = []
    if target_dir.exists():
        for item in target_dir.rglob("*.csv"):
            try:
                stat = item.stat()
            except FileNotFoundError:
                continue
            files.append(
                {
                    "path": str(item.resolve()),
                    "name": item.name,
                    "size_bytes": stat.st_size,
                    "modified": stat.st_mtime,
                }
            )
    return {
        "ok": True,
        "message": f"Found {len(files)} CSV file(s)",
        "data": {"files": files, "root": str(target_dir)},
        "resources": [],
    }


def read_csv(file_path: str, nrows: int | None = 20) -> dict:
    """Preview a CSV file without leaving the sandbox."""

    ensure_data_root()
    sandbox_roots = get_data_roots()
    try:
        resolved = safe_path(sandbox_roots, file_path)
    except SandboxViolationError as exc:
        return {"ok": False, "message": str(exc), "data": {}, "resources": []}

    if not resolved.exists():
        return {
            "ok": False,
            "message": f"CSV file not found: {resolved}",
            "data": {},
            "resources": [],
        }

    frame = pd.read_csv(resolved)
    preview = to_json_serialisable(frame, max_rows=nrows)
    dtypes = {col: str(dtype) for col, dtype in frame.dtypes.items()}

    return {
        "ok": True,
        "message": f"Loaded {resolved.name} (showing up to {nrows or 'all'} rows)",
        "data": {
            "path": str(resolved),
            "row_count": int(frame.shape[0]),
            "column_names": list(frame.columns),
            "dtypes": dtypes,
            "preview": preview,
        },
        "resources": [str(resolved)],
    }


def write_csv(file_path: str, rows: Sequence[dict]) -> dict:
    """Persist row dictionaries to a CSV file inside the sandbox."""

    ensure_data_root()
    sandbox_roots = get_data_roots()
    try:
        resolved = safe_path(sandbox_roots, file_path)
    except SandboxViolationError as exc:
        return {"ok": False, "message": str(exc), "data": {}, "resources": []}

    resolved.parent.mkdir(parents=True, exist_ok=True)
    frame = normalise_records(rows)
    frame.to_csv(resolved, index=False)

    return {
        "ok": True,
        "message": f"Wrote {frame.shape[0]} row(s) to {resolved.name}",
        "data": {
            "path": str(resolved),
            "row_count": int(frame.shape[0]),
            "columns": list(frame.columns),
        },
        "resources": [str(resolved)],
    }
