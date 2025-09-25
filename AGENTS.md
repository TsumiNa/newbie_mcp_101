# Repository Guidelines

## Project Structure & Module Organization
Source code lives in `src/newbie_mcp_101`; `main()` in `__init__.py` powers the `newbie-mcp-101` console script defined in `pyproject.toml`. Add modules under `src/newbie_mcp_101/` and keep the entrypoint thin by delegating to helpers. Place tests in a root `tests/` package that mirrors the src layout, and store fixtures or sample data under `assets/` (document their consumers).

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate` — create a local Python 3.12+ environment.
- `pip install -e .` — install in editable mode so CLI changes show up instantly.
- `newbie-mcp-101` or `python -m newbie_mcp_101` — smoke-test the entrypoint.
- `pytest` — run the suite; add `-q` for concise output and `--maxfail=1` while iterating.

## Coding Style & Naming Conventions
Follow PEP 8: 4-space indentation, `snake_case` for modules/functions, `PascalCase` for classes, constants in upper snake. Annotate public APIs and add short docstrings when behavior is non-obvious. No formatter is pinned yet; run `black .` and tidy imports with `isort` or `ruff --fix` before committing.

## Testing Guidelines
Pytest lives in `tests/`; `tests/test_main.py` demonstrates asserting the CLI greeting via `capsys`. Name new files `test_*.py`, mirror module paths (`tests/test_module.py` for `src/newbie_mcp_101/module.py`), and co-locate data helpers with the tests that use them. Run `pytest --cov=src/newbie_mcp_101 --cov-report=term-missing` before each PR and keep line coverage ≥90%, noting any intentional gaps.

## Commit & Pull Request Guidelines
History is empty, so start clean: keep commits focused, use imperative subjects (`Add CLI greeting`), and optionally prefix with Conventional Commit types (`feat:`, `fix:`). Pull requests should summarize scope, link issues, list test commands, and include screenshots or logs when behavior changes. Request review only after the suite passes locally or in CI.

## Security & Configuration Tips
Do not commit secrets or personal data. Keep per-user settings in ignored `.env.local` files. Before releasing, confirm `pyproject.toml` metadata, bump the version, and rebuild artifacts to ensure only intended modules ship.
