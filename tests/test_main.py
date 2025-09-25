import pytest

from newbie_mcp_101 import main
from newbie_mcp_101.utils import DEFAULT_DATA_ROOT, ensure_data_root, safe_path, SandboxViolationError


def test_main_callable_without_running_server():
    # Ensure CLI entrypoint is importable without side effects.
    assert callable(main)


def test_data_root_is_created(tmp_path):
    root = ensure_data_root(DEFAULT_DATA_ROOT)
    assert root.exists()
    assert root.name == DEFAULT_DATA_ROOT.name


def test_safe_path_enforces_sandbox(tmp_path):
    root = ensure_data_root(tmp_path / "sandbox")
    inside = safe_path(root, "example.csv")
    assert inside == root / "example.csv"

    with pytest.raises(SandboxViolationError):
        safe_path(root, "../outside.csv")
