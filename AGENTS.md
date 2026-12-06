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
- `ks_pca` reports `min(1, k * min_p)` from `_ks_pca_test_arrays` (`k` components, smallest two-sample KS p). The statistic stays the max KS statistic. On the i.i.d. null (seeds 0–299, 40 v 40, 3-D) the 5% rejection rate was 20/300 = 0.0667 before the correction and 10/300 = 0.0333 after. `tests/detection/test_ks_pca_bonferroni.py` locks the formula in the gate; the 300-seed size check is `@pytest.mark.slow` (13s).
- `mmd_ts` tests `mapped_df_diff` inside `test_breakpoint` when `find_and_test_bkpts` passes the `[start, end)` slice of `mapped_df_diffs[0]`. Other choices ignore that frame. Omitting it leaves `mmd_ts` on the level series, so the seed-0 mean-shift locks stay valid. On a seed-0 random walk (n=80, increment scale ×3 from row 40, window 40, 50 permutations) `mmd_no_ts` is stat 1.1799603008894999, p 1/51, accept, and `mmd_ts` on the diff map is stat 0.3372798263021187, p 1/51, accept. `tests/detection/test_mmd_ts_diffs.py`. `mmd_no_ts` and `mmd_perm` ignore a supplied difference frame. On the seed-0 mean-shift fixture (n=80, `f0 += 0.3` from row 40, window 20 at index 40) both report statistic 0.0826395089853662; p-values stay 7/51 and 8/101, and neither accepts. `tests/detection/test_mmd_level_regression.py`.
- `test.permutation` is validated on `TestConfig`, copied onto every `test_param_combos` yield, and passed by `test_breakpoint` into `mmd_*`, `energy_distance`, and `multivariate_cusum`. `_permutation_test` uses circular blocks when `scheme` is `block`; `"auto"` is `ceil((1 + rho) / (1 - rho))` clipped to `[1, n/4]`. Default `iid` keeps the historical in-place `Generator(0)` row shuffle. `tests/detection/test_iid_permutation_regression.py` locks that path (explicit `iid`, omitted permutation, and default runner kwargs) on seed 0, n=80, `f0 += 0.3` from row 40. Hotelling T² and KS-PCA ignore the setting.
- `test.multiple_testing` defaults to `none`. `bh` runs `fdr_control_breakpoints` on every candidate `find_and_test_bkpts` tested, at that combo's `significance_level`, after the recursion. BH rejects are appended to `invalid_bkpts`. BH does not remove the bias from testing the search's own best split: the recursion still nominates that split and the p-value uses the same rows. A candidate the search did not already accept is not promoted. The depth-2 pure-noise size check (`tests/detection/test_multiple_testing_size.py`, seeds 1000–1039) was 5/40 = 0.125 with `none` and 2/40 = 0.050 with `bh`, which meets the plan bar that `bh` is no higher, so sample splitting was not added as a follow-up item. When every tested p-value is at most α, BH keeps them all, because the rank-m threshold is α. When `n_permutations` is unset, `bh` raises it to `max(default, ceil(M / alpha) - 1)` where `M = _bh_family_cap(depth, n_bkps)` (`2^depth - 1` segments, one candidate each when `n_bkps == 1`, else 40 per segment) so `1 / (N + 1) <= alpha / M`. Depth 2 at α = 0.05 uses 59. An explicit count is not raised. `none` does not rewrite the count. `tests/detection/test_multiple_testing.py` locks the default, a marginal p=0.04 among three nulls (rank-1 threshold 0.0125), the depth-2 unset count 59, and that an explicit 40 is left alone.
- `test.n_permutations` defaults to `null`. `test_breakpoint` then uses 50 (100 for `mmd_perm`), raised to `max(default, ceil(2 / alpha) - 1)` so `1 / (N + 1) < alpha`. At α = 0.05 that stays 50 or 100, except the `bh` family raise above. `tests/detection/test_n_permutations.py` `test_alpha_0_05_unset_count_pvalues_match_historical` locks those p-values on the seed-0 n=80 `f0 += 0.3` fixture (7/51, 8/101, 8/51, 1/51). An explicit count is not raised. When that count leaves `1 / (N + 1) >= alpha` on a permutation test, `_warn_explicit_permutation_floor` logs once per `(choice, N, alpha)`. Hotelling T² and KS-PCA ignore the count and do not warn.
- Robustness and uncertainty call `omit_unattainable_significance_levels` before one-at-a-time perturbations. A `significance_level` value is dropped when `1 / (N + 1) >= alpha` for any configured permutation test. `N` is the explicit `test.n_permutations`, or the same raised unset count `test_breakpoint` uses. The drop is logged once per `(alpha, blocking choices and counts)`. Non-permutation tests keep every level. The input perturbation mapping is not mutated. The persistence check uses a depth-1 baseline: depth 2 also accepts a noise split on the same series, and `min_regime_length=40` then drops the true break, so persistence is not 1.0 even after α = 0.01 is removed. Raw dimred and a raw feature map keep that check deterministic; RFF is still unseeded.
- `uv run mypy src` is not a project gate. mypy is not a dependency; a one-off check reported 393 pre-existing errors. The Ralph gate is `uv run pytest -x -q -m "not slow"`. A log that ends in `Failed to spawn: mypy` means the extra command was not installed, after pytest had already passed.
- Do not import a `test_*` name into a test module under that name: pytest collects it. Alias the import (`test_breakpoint` included; a generator named `test_*` is also rejected for `yield`).
- The Ralph gate imports `gulfstream.gui`, so the environment needs `uv sync --extra gui` or collection fails with `No module named 'PySide6'`.
