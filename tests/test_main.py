import pytest

from newbie_mcp_101 import main
from newbie_mcp_101.utils import (
    DEFAULT_DATA_ROOT,
    SandboxViolationError,
    ensure_data_root,
    get_data_roots,
    safe_path,
    set_data_root,
    set_data_roots,
)


def test_main_callable_without_running_server():
    # Ensure CLI entrypoint is importable without side effects.
    assert callable(main)


def test_data_root_is_created(tmp_path):
    target = tmp_path / "sandbox"
    try:
        root = ensure_data_root(target)
        assert root.exists()
        assert root == target.resolve()
    finally:
        set_data_root(DEFAULT_DATA_ROOT)


def test_safe_path_enforces_sandbox(tmp_path):
    try:
        root = ensure_data_root(tmp_path / "sandbox")
        inside = safe_path(get_data_roots(), "example.csv")
        assert inside == root / "example.csv"

        with pytest.raises(SandboxViolationError):
            safe_path(get_data_roots(), "../outside.csv")
    finally:
        set_data_root(DEFAULT_DATA_ROOT)


def test_safe_path_supports_multiple_roots(tmp_path):
    roots = [tmp_path / "root_a", tmp_path / "root_b"]
    try:
        set_data_roots(roots)
        ensure_data_root()

        relative = safe_path(get_data_roots(), "relative.csv")
        assert relative == roots[0].resolve() / "relative.csv"

        inside_second = roots[1] / "nested" / "file.csv"
        inside_second.parent.mkdir(parents=True, exist_ok=True)
        resolved = safe_path(get_data_roots(), str(inside_second))
        assert resolved == inside_second.resolve()

        with pytest.raises(SandboxViolationError):
            safe_path(get_data_roots(), str(tmp_path / "outside.csv"))
    finally:
        set_data_root(DEFAULT_DATA_ROOT)
