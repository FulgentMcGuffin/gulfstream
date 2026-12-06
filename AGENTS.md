---
name: agents
description: Always-loaded project anchor for the Ralph loop. Project identity, non-negotiables, commands, and operational notes.
last_updated: 2026-12-06
---

# gulfstream

## What This Is
A regime-detection library, CLI and desktop app that finds structural breaks in dated multivariate time series (FX and yield curves) with dimensionality reduction, kernel feature maps, candidate search and two-sample tests (Graph 1), and refines them with targeted re-detection (Graph 2).

## Non-Negotiables
- Default behaviour changes only where an `IMPLEMENTATION_PLAN.md` item says so. Otherwise add an opt-in setting whose default reproduces today's output.
- Every new config field gets a pydantic field in `common/config.py`, a `FieldSpec` in `gui/spec.py` (`tests/gui/test_spec_coverage.py` enforces this), and a line in `README.md`.
- polars at the boundaries (not pandas), pydantic for config, `StrEnum` options in `common/options.py`. The workflow package must import without Qt (`tests/workflow/test_no_qt_dependency.py`).
- Tests are deterministic (fixed seeds) and fast. Anything spawning a subprocess or taking more than a few seconds is `@pytest.mark.slow`.
- Never commit datasets, `outputs/`, `out/`, `.ralph/`, secrets, or notebook outputs.

## Commands
- Sync environment: `uv sync --extra gui`
- Tests (Ralph gate): `uv run pytest -x -q -m "not slow"`
- Full tests: `uv run pytest`
- Lint (optional, not a dev dependency): `uvx ruff check src tests`
- Smoke run: `uv run python -m gulfstream.cli --config config/graph1/default_core.yaml --source-config config/sources/synthetic.yaml`

## Operational notes
- Background: `Gulfstream-Manual.pdf` (Chapter 18) explains each plan item. The fixtures quoted in the plan (seeds, sizes, break locations) are the ones used in the manual's figures.
- Breakpoints are row indices into the feature frame; `SegmentResults.labels` are contiguous run ids.
- Graph 2 calls `run_single_segmentation`, so changes in `detection/` affect both graphs.
- `test.permutation` is validated on `TestConfig` and copied onto every `test_param_combos` yield. `_permutation_test` honours `scheme` / `block_length` (circular blocks when `scheme` is `block`; `"auto"` is `ceil(1 / (1 - rho))` clipped to `[1, n/4]`). `test_breakpoint` still calls the permutation tests without that setting, so pipeline p-values stay on the i.i.d. shuffle.
- Do not import a `test_*` generator into a test module under that name: pytest collects it and rejects `yield`. Alias the import.
- The Ralph gate imports `gulfstream.gui`, so the environment needs `uv sync --extra gui` or collection fails with `No module named 'PySide6'`.
