from pathlib import Path

import pytest

import newbie_mcp_101.__main__ as main_module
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


def test_main_combines_flag_and_positional_workdirs(monkeypatch, tmp_path):
    calls: list[Path] = []

    def fake_run() -> None:
        calls.append(Path("run"))

    monkeypatch.setattr(main_module.mcp, "run", fake_run)

    flagged_a = tmp_path / "flag_a"
    flagged_b = tmp_path / "flag_b"
    positional = tmp_path / "pos"

    main([
        "start",
        "-w",
        str(flagged_a),
        str(flagged_b),
        str(positional),
    ])

    assert calls, "mcp.run should be invoked once"

    configured_roots = get_data_roots()
    expected = (
        flagged_a.resolve(),
        flagged_b.resolve(),
        positional.resolve(),
    )
    assert configured_roots == expected
    for root in configured_roots:
        assert root.exists(), f"Expected sandbox directory {root} to exist"
