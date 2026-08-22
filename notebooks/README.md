# Gulfstream tutorial notebooks

Walkthroughs using the public `gulfstream` API.

| Notebook | Data |
|----------|------|
| [`01_ycs_zero_rates_workflow.ipynb`](01_ycs_zero_rates_workflow.ipynb) | User supplied yield curve and FX data |
| [`02_equity_eod_workflow.ipynb`](02_equity_eod_workflow.ipynb) | User supplied equity data |
| [`03_faker_hmm_workflow.ipynb`](03_faker_hmm_workflow.ipynb) | Faker HMM panel (~10y daily, 10 features, 4 regimes with 2 repeating; each regime = 2-state MVN HMM) |
| [`04_parquet_hmm_workflow.ipynb`](04_parquet_hmm_workflow.ipynb) | Same HMM panel via parquet (`data/synthetic/hmm_panel.parquet`) |
| [`05_ycs_panelyzer_workflow.ipynb`](05_ycs_panelyzer_workflow.ipynb) | Same YCS DuckDB window; features via panelyzer (Parts A–C only) |
| [`06_opt_in_stages_workflow.ipynb`](06_opt_in_stages_workflow.ipynb) | Same equity EOD DuckDB data as `02`, smaller 8-ticker panel |

Notebooks `01`–`05` each:

- **Parts A–E** — PCA / kPCA / DMD / t-SNE / UMAP with Graph 1 (`run_single_segmentation`) + Graph 2 (`refine_regimes`)
- **Parts F–N** — Search, tests, ESS window, classical detectors, TFT, curve/ICA dimred
  - Search (Part F in `01`/`02`, Part D in `03`/`04`) now covers **six** `algo.search_method`
    values: Binseg, BottomUp, WBS, BOCPD, MOSUM moving-sum scanner and
    exact kernel change-point detection (KCP), each its own subsection
    against the PELT baseline
- **Part M** — Product: uncertainty bands + CI ribbon overlays, Excel export (`export.excel`), NDJSON event stream (`events`), streaming Graph 1, panel joint breakpoints
- **Part N** — Graph 2 retrain scores (`retrain.score_method`): compare pick tables, then run Graph 2 with `mse_on_diff` / `factor_residual` / `energy_split` / `mmd_split`
- **Comparison** — covering, **adjusted Rand index**, and breakpoint F1 (notebooks 03/04 score against **ground-truth** outer breakpoints); now also includes MOSUM/KCP rows

`05` stops after Part B's Graph 1 + Graph 2 pair, then adds a standalone **Part C**
(C.1 MOSUM, C.2 KCP — Graph 1 only, no Graph 2 seeding) as its search demo, since it
has no Part F/D of its own. `06` is shaped differently still — see below.

### 06 — opt-in stages (regime-aware z-scores, breakpoint-count learning, forecasting)

Instead of sweeping dimred/search/test knobs, `06_opt_in_stages_workflow.ipynb` exercises
the three **opt-in, disabled-by-default** `Config` sections wired into Graph 1 / Graph 2 —
`zscore`, `bkpt_selection`, and `forecast` — each run **twice** (off vs on) so you see the
actual difference in result, not just that the code runs:

| Part | Stage | Config section | Compares |
|------|-------|-----------------|----------|
| A | Regime-aware Mahalanobis z-scores (`gulfstream.metrics.regime_zscores`) | `zscore` | naive (one global covariance) vs regime-aware (`pooled`) whitening |
| B | Elbow-method breakpoint-count learning (`gulfstream.detection.bkpt_selection`) | `bkpt_selection` | fixed `algo.regimes` vs learned count (classical k-means) |
| C | XGBoost lag-feature forecast (`gulfstream.forecast.xgboost_forecast`) | `forecast` (`method: xgboost`) | vs a naive-persistence baseline |
| D | TCN forecast (`gulfstream.forecast.tcn_forecast`) | `forecast` (`method: tcn`) | vs a naive-persistence baseline |

Part E is a bonus section (not an opt-in stage — `algo.search_method` has always
defaulted to `pelt`) that reuses the Part 3 baseline params and swaps only
`algo.search_method` to `mosum` (E.1) then `kcp` (E.2) via `detect_regimes`
directly, comparing breakpoints back against the PELT baseline with
`breakpoint_precision_recall_f1`. It's folded into the Comparison summary table too.

It loads its own small equity panel directly via DuckDB (no `config/sources/*.yaml`) and
builds `Config` dicts inline rather than reading `config/graph1/*.yaml`, since the point is
the `zscore` / `bkpt_selection` / `forecast` sections themselves — `default_core.yaml` is
still used as the base via `utils.read_config_yaml`, same as notebook 02. Part A.2 also
demonstrates that `zscore` / `forecast` only land on the object **Graph 2**
(`refine_regimes()`) returns by default — see the notebook's intro cell for why
`detect_regimes()` (Graph 1) doesn't carry them without extra plumbing.

```bash
uv sync
uv run jupyter lab notebooks
```

Or open the `.ipynb` files in Cursor / VS Code with the project `.venv`.

### No-code alternative: the desktop app

Everything these notebooks configure in Python is also reachable from the desktop
workflow builder, for colleagues who do not write code:

```bash
uv sync --extra gui
uv run gulfstream-gui
```

It walks through data → detection → refinement → prediction → checks, exposing every
`Config` setting through guided forms, and saves the whole workflow to a single
`.gsflow.yaml` that replays exactly — with the app, or without it:

```bash
uv run gulfstream-replay my_analysis.gsflow.yaml
```

**Workflow → Start from a template** seeds it from the same `config/graph1/*.yaml` and
`config/graph2/*.yaml` files these notebooks use, and **Workflow → Export for the command
line** writes a `source.yaml` + `config_<stage>.yaml` pair you can hand back to
`python -m gulfstream.cli`. See the [main README](../README.md#desktop-app) for details.

### Plotnine return helpers

Each workflow notebook defines `run_g1` / `run_g2` helpers that optionally return plotnine `ggplot` objects for notebook inspection:

- **Graph 1** — `proc, fig = run_g1(..., return_fig=True)` returns the regime shading plot as `fig`.
- **Graph 2** — `out_dir, refined, figs = run_g2(..., return_figs=True)` returns a dict `figs` with keys `retrain_iteration_0`, … (score heatmaps) and `regime` (final shading plot).
- **Standalone `plot_regimes(...)`** — Part K product cells assign the returned ggplot to a `fig_*` variable (`emit=False`) and display it explicitly.

Default calls (no flags) keep prior auto-display behavior.

**TFT (Part I):** All notebooks call TFT through `run_g1` / `run_single_segmentation`, which uses `gulfstream.detectors.tft`. Feature columns containing `.` (common on equity tickers) are renamed automatically before training — no notebook-side sanitization is required.

Artifacts land under `outputs/notebooks/{ycs,equity,faker_hmm,parquet_hmm,ycs_panelyzer,opt_in_stages}/…` (Part M under `…/product/`, Part N under `…/graph2_scores/`; `06`'s Graph 2 run under `…/opt_in_stages/graph2/`). Close any client that has a DuckDB file open if a notebook cannot acquire a read lock.

Source YAMLs:

- YCS: `config/sources/notebook_ycs.yaml`
- YCS + panelyzer: `config/sources/notebook_ycs_panelyzer.yaml` → `config/features/ycs_panelyzer_subset.yaml`
- Faker HMM: `config/sources/notebook_faker_hmm.yaml`
- Parquet HMM: `config/sources/notebook_parquet_hmm.yaml` (`create_if_missing: true`)
- Equity (`02` and `06`): queried directly from `D:/data/duckdb/equity_eod_data.duckdb` in-notebook — no source YAML; `06` still loads its base algo params from `config/graph1/default_core.yaml`

- Product YAML: `config/graph1/graph1_export_events.yaml`, `graph1_streaming_expanding.yaml`, `graph1_panel_joint.yaml`, `graph1_uncertainty_bands.yaml`
- Graph 2 score YAML: `config/graph2/full_graph2.yaml`, `graph2_score_diff.yaml`, `graph2_score_factor.yaml`, `graph2_score_energy.yaml`, `graph2_score_mmd.yaml`
- Search example YAML: `config/graph1/graph1_wbs_search.yaml`, `graph1_bocpd_search.yaml`, `graph1_mosum_search.yaml`, `graph1_kcp_search.yaml` (used directly by `05`'s CLI-equivalents cell)
