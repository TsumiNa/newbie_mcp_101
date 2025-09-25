"""Pytest fixtures for newbie_mcp_101 tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from newbie_mcp_101.utils import get_data_roots, set_data_roots


@pytest.fixture(autouse=True)
def sandbox_root(tmp_path: Path) -> Iterator[Path]:
    """Isolate the sandbox roots to a temporary directory for each test."""

    previous_roots = get_data_roots()
    root = tmp_path / "sandbox"
    set_data_roots([root])
    try:
        yield root
    finally:
        set_data_roots(previous_roots)
