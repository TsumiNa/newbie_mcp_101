Title: newbie_mcp_101: Async FastMCP 2.x Server for Materials Data (CSV I/O, Mock Data, Non-blocking Training, and Reporting)

Goal: Generate a fully working Python project named newbie_mcp_101 that exposes a FastMCP 2.x stdio server. It must provide tools for:
1.	CSV file management (list/read/write) under a sandboxed data/ root
2.	Mock data generation for regression/classification demos
3.	Non-blocking model training (Random Forest; regression/classification) using a background process (so the MCP server never blocks)
4.	Result analysis that creates a plot (scatter for regression; confusion matrix for classification) and a Markdown report, returning the report content and artifact paths to the MCP client

All README text and code comments must be in English. Target audience: materials scientists who already know MCP basics and want to connect this server to VS Code + GitHub Copilot (Agent Mode). Do not cover ChatGPT Desktop.

⸻

A) Project Setup
* Package name: newbie_mcp_101
* Entry point: newbie_mcp_101/__main__.py so it runs with:

uv python -m newbie_mcp_101

(Also show uv run python -m newbie_mcp_101 as an alternative.)

* Use uv for environment/deps and hatchling (hatch backend) for build system.
* Dependencies: fastmcp>=2.0, pandas, scikit-learn, matplotlib.
* Provide .gitignore (ignore .venv, __pycache__, images, etc.).

pyproject.toml requirements (hatch backend):
* [build-system] uses hatchling
* [project] includes name newbie_mcp_101, version, description, authors
* [project.dependencies] includes the libs above

⸻

B) Folder Structure

newbie_mcp_101/src/newbie_mcp_101/
  __init__.py
  __main__.py          # MCP server entry point (stdio)
  io_tools.py          # CSV list/read/write
  mock_tools.py        # mock data generator
  train_tools.py       # async submit/poll/cancel training
  analyze_tools.py     # analyze predictions + generate report/figure
  utils.py             # safe paths, metrics, plotting helpers
  workers.py           # background worker functions (picklable)
data/                  # user/ generated CSVs (not tracked)
pyproject.toml
README.md
.gitignore


⸻

C) MCP Server (FastMCP 2.x)
* Use from fastmcp import FastMCP and mcp.run() with stdio.
* Register tools via @mcp.tool with type hints and docstrings.
* All tool return values must be JSON-serializable dicts:

{
  "ok": bool,
  "message": str,          # short human-readable status
  "data": {...},           # tool-specific payload
  "resources": list[str]   # absolute paths or URIs to artifacts (optional)
}



⸻

D) Tools and Behavior

1) CSV Management (io_tools.py)
* list_csv_files(base_dir: str = "data") -> dict
* Recursively list CSV files under base_dir.
* Enforce sandbox: no path traversal outside the resolved root.
* read_csv(file_path: str, nrows: int | None = 20) -> dict
* Return preview (first nrows), column names, dtypes, row count.
* write_csv(file_path: str, rows: list[dict]) -> dict
* Create or overwrite CSV from rows (list of records). Return basic stats.
* Implement safe_path(root: Path, user_path: str) -> Path in utils.py to ensure resolved paths stay inside the root (data/ by default). Reject otherwise.

2) Mock Data Generator (mock_tools.py)
* generate_mock_data( out_path: str, task: str, n_samples: int = 200, n_features: int = 6, noise: float = 0.1, n_classes: int = 3, random_state: int = 42 ) -> dict
* task ∈ {"regression","classification"}
* For regression: use sklearn.datasets.make_regression with n_informative ~ n_features//2, noise=noise.
* For classification: use sklearn.datasets.make_classification with n_informative ~ n_features//2, n_redundant=0, n_repeated=0, n_classes=n_classes.
* Save under data/ (enforce sandbox).
* Columns:
* Features named x1, x2, ..., xN
* Target named y (regression) or label (classification; allow string labels).
* Return absolute path and a small preview (head + shape).

3) Non-blocking Training (train_tools.py + workers.py)

Provide three MCP tools:
* submit_training( file_path: str, task: str, target: str, features: list[str], test_size: float = 0.2, random_state: int = 42, results_dir_name: str = "results", n_estimators: int = 200, max_depth: int | None = None ) -> dict
* Validate inputs, then submit a background job to concurrent.futures.ProcessPoolExecutor(max_workers=2) (or multiprocessing).
* Return immediately with a generated task_id (UUID) and a short summary.
* Do not block the MCP server stdio loop.
* get_training_status(task_id: str) -> dict
* Returns { status: "queued"|"running"|"done"|"error", progress: 0..1, message, data }.
* On "done", include artifact paths and metrics.
* cancel_training(task_id: str) -> dict (optional but nice-to-have)
* Try to cancel if still queued; return outcome.

Background worker (workers.py):
* Implement a picklable pure function that:
	1.	Loads the CSV, selects features + target, drops rows with NA in those columns (document this choice).
	2.	Train/test split by test_size and random_state.
	3.	Build pipeline:
* Regression: OneHotEncode categorical features (if any) + RandomForestRegressor(n_estimators, max_depth, random_state).
* Classification: LabelEncoder for target (store mapping in model_meta.json) + OneHotEncode categorical features + RandomForestClassifier(n_estimators, max_depth, random_state).
	4.	Compute metrics:
* Regression: R², MAE, RMSE
* Classification: accuracy, macro precision/recall/F1
	5.	Save artifacts to <csv_dir>/<results_dir_name>/ (create if missing):
* model_meta.json — with: task, dataset absolute path, target, features, split params, model hyperparams, metrics, timestamp, and (if classification) label mapping.
* predictions.csv — exact columns:
* "True": ground-truth target
* "Test": model predictions
* "Label": "train" or "test"
* Return artifact paths + metrics for the registry.

Task registry (in-memory)
* In train_tools.py, maintain a thread-safe dict:

tasks = {
  task_id: {
    "future": Future,
    "status": "queued|running|done|error",
    "paths": {...},     # model_meta.json, predictions.csv, results_dir
    "metrics": {...},   # computed metrics
    "error": str | None
  }
}


* Attach Future.add_done_callback to update status/metrics on completion.
* Document that restarting the server clears in-memory tasks.

4) Analysis & Reporting (analyze_tools.py)
* analyze_results(results_csv_path: str, model_meta_path: str) -> dict
* Load predictions.csv + model_meta.json.
* If task == "regression":
* Produce scatter plot of True vs Test, colored/marked by Label (train/test), with a y=x reference line; proper labels/title; save figure.png.
* If task == "classification":
* Build confusion matrix on the test subset; annotate axes with class names; compute per-class precision/recall/F1 and include a short summary.
* Create report.md in the same results folder:
* Include dataset path/name, target, features, split sizes, key metrics, and short “materials-science-friendly” interpretation notes (e.g., overfitting signs, class imbalance hints, next steps).
* Return:
* Inline Markdown content as a string (for MCP client rendering)
* Absolute paths (and resource URIs if you add them) to report.md and figure.png.

⸻

E) Security & Robustness
* Strictly sandbox all file operations under a configured root (default data/), using safe_path to normalize/resolve and ensure containment.
* Validate file existence and column names; raise ValueError with helpful messages.
* Keep previews small (e.g., nrows=20); never dump entire CSV contents in tool returns.
* All plots with matplotlib; save to disk with tight layout.
* Cap background workers (max_workers=2) for demo stability.

⸻

F) Developer Experience & Docs
* English docstrings and comments everywhere.
* Type hints for public functions.
* Keep functions under ~100 LOC; factor helpers into utils.py.
* README.md must include:
* Quickstart with uv:

uv sync
uv python -m newbie_mcp_101
# (or) uv run python -m newbie_mcp_101


* VS Code + GitHub Copilot Agent Mode setup:

```json
{
  "mcp.servers": {
    "newbie_mcp_101": {
      "command": "uv",
      "args": ["python", "-m", "newbie_mcp_101"],
      "transport": "stdio",
      "enabled": true,
      "env": { "PYTHONUNBUFFERED": "1" }
    }
  }
}
```

* Demo flow (sample prompts):
* “List CSVs under data”
* “Generate mock regression data with 300 samples to data/mock_reg.csv”
* “Read data/mock_reg.csv (preview 15 rows)”
* “Submit training on data/mock_reg.csv for regression: target=y, features=[x1,x2,x3,x4]”
* “Check training status <task_id>”
* “Analyze results from /predictions.csv and /model_meta.json”
* Two toy CSV snippets inline for copy-paste:
* regression_demo.csv with numeric y
* classification_demo.csv with categorical label
* Note the limitation that task state is in-memory and will be lost on restart.

G) Deliverables
1.	newbie_mcp_101/__main__.py — FastMCP 2.x stdio server registering all tools
2.	newbie_mcp_101/io_tools.py, mock_tools.py, train_tools.py, analyze_tools.py, utils.py, workers.py
3.	pyproject.toml — hatchling backend; runtime dependencies
4.	README.md — English; install/run; VS Code config; demo steps; limitations
5.	.gitignore
