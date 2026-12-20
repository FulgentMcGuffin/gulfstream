# Gulfstream

⭐ If you find this repository useful, please **consider starring it**.

Gulfstream implements pipelines for detecting structural breaks between time series regimes. We use the example of FX and yield-curve data, but any time series dataset will work. The core data structure must be (one or more) **polars** `DataFrame` with a required `date` column (`gulfstream.common.frames`; values may be Date or Datetime). 

Two pipeline modes share one CLI / API surface (`--mode graph1|graph2`):

- **Feature engineering (optional)** — Data can be fed in raw (leaving feature engineering to the user) or the user can supply their own feature engineering method or reuse internally available methods, see `[config/sources](config/sources/)` for examples. We also provide short-hand evaluation expressions (which can include user provided functions) for the creation of features through the use of [Panelyzer](https://github.com/FulgentMcGuffin/panelyzer), see `[notebook_ycs_panelyzer.yaml](config/sources/notebook_ycs_panelyzer.yaml)`.
- **Graph 1** — one-shot regime detection over the full series. Default backend (`algo.detection_backend: kernel_ruptures`): features → PCA/kPCA/DMD → RFF → ruptures (PELT / Binseg / BottomUp / WBS / BOCPD / MOSUM / KCP) → MMD, energy-distance, or other `test.choice` methods → postprocess, then optional plots, insights, explainability, robustness, stability, uncertainty, Excel export, and NDJSON events. Set `detection_backend: classical` to use hard-label detectors (`ClassicalDetector`: k-means, HMM, jump model, sticky HDP-HMM, GARCH, MS-VAR, …) instead of the ruptures+MMD stack.
- **Graph 2** — iterative refinement of a Graph 1 segmentation: build a feature×regime score heatmap (`retrain.score_method`, default L2), pick the worst regime and features, re-run detection on that slice, merge breakpoints, and repeat until the score is below `threshold` or `max_iter` is hit (works with either backend).
- **Opt-in stages (disabled by default)** — regime-aware Mahalanobis z-scores, elbow-method breakpoint-count learning, and post-regime forecasting (XGBoost / TCN) are wired into both graphs as `zscore` / `bkpt_selection` / `forecast` config sections that default to `enabled: false`, so leaving them alone reproduces today's behavior exactly. See [Opt-in stages](#opt-in-stages-zscore--bkpt_selection--forecast) below and `notebooks/06_opt_in_stages_workflow.ipynb` for a before/after walkthrough.

Classical detectors also appear as **soft dimred embeddings** (`algo.dimred: [kmeans|hmm|…]`) feeding the kernel_ruptures path — orthogonal to hard-label `detection_backend: classical`.

One of the results of this is the identification of stable regimes alongside their distinguishing markers:

| | | |
|:---:|:---:|:---:|
| ![Shallow explainability tree](resources/images/03_shallow_exp_tree.png) | ![Mahalanobis distance matrix](resources/images/31_mahalanobis_matrix.png) | ![Transition distances](resources/images/32_transition_distance.png) |
| *Shallow explainability tree* | *Regime pairwise Mahalanobis distance* | *Distance-similarity matrix* |

<p align="center">
  <img src="resources/images/pca_regimes.png" alt="Graph 1 PCA regime plot" width="100%">
</p>
<p align="center"><em>Graph 1 · PCA regime shading on stock log returns (equity notebook)</em></p>

For notebooks and scripts, prefer the **public API** in `gulfstream.api` (re-exported from `import gulfstream`): `load_features`, `detect_regimes`, `detect_regimes_incremental`, `detect_regimes_panel`, `refine_regimes`, `run_single_segmentation`, `plot_regimes`, and `regime_intervals`. Pipeline internals (`run_graph1`, Hamilton drivers, etc.) remain available but are not the supported entry point.

Single-pass segmentation — shared by Graph 2 and the robustness/stability stages — and CLI feature loading are implemented as [Apache Hamilton](https://hamilton.apache.org/) dataflows under `gulfstream.pipelines.hamilton`.

## Setup

```bash
uv sync                  # library + CLI
uv sync --extra gui      # adds the desktop app (PySide6)
```

## Desktop app

`gulfstream-gui` is a workflow builder for people who do not write Python. It walks
through data → detection → refinement → prediction → checks, exposes **every**
`Config` setting through guided forms with plain-English help, previews your data
before you configure an algorithm against it, runs the pipeline, and shows the
regimes it found.

```bash
uv run gulfstream-gui                              # start empty
uv run gulfstream-gui my_analysis.gsflow.yaml      # open a saved workflow
```

A workflow saves to a single self-contained `.gsflow.yaml` holding the inlined data
source, the full configuration for each stage, the random seed, and fingerprints of
any external data files. It replays exactly — from the app, or without it:

```bash
uv run gulfstream-replay my_analysis.gsflow.yaml
```

Every run writes a dated folder under `outputs/runs/` containing the charts, the
Excel workbook, the `source.yaml` and `config_<stage>.yaml` that were actually used
(so the run also reproduces through `python -m gulfstream.cli`), and a `run.json`
recording the results alongside the git revision and library versions that produced
them. The app's Results step lists past runs and reopens any of them exactly as they
were.

Notes:

- The GUI never runs a pipeline in-process. It launches `gulfstream-replay` as a
  child process, so Stop is a real cancel and a crash in a native library cannot
  take the window down.
- **Show every setting** switches between the ~30 settings that usually matter and
  the full surface. A test fails the build if any config field is unreachable.
- Fields that are lists in the config are parameter *sweeps*; the Detection step
  shows how many runs your choices imply before you start one.
- Refinement's interactive mode, which prompts on stdin from the CLI, becomes a
  dialog showing the feature×regime heatmap's suggestion.

## Run

The CLI separates *what* you analyze from *how* you analyze it. A **source YAML** (`--source-config`) defines the input data; an **algo YAML** (`--config`) defines detection settings and post-run metrics. Use `--mode` to pick `graph1` or `graph2`. If you omit `--mode`, Graph 2 is selected automatically when the config contains a `retrain` section.

The CLI separates *what* you analyze from *how* you analyze it. A **source YAML** (`--source-config`) defines the input data; an **algo YAML** (`--config`) defines detection settings and post-run metrics. Use `--mode` to pick `graph1` or `graph2`. If you omit `--mode`, Graph 2 is selected automatically when the config contains a `retrain` section.

```bash
# Core path (deferred stages off), synthetic jump data
uv run python -m gulfstream.cli --config config/graph1/default_core.yaml --source-config config/sources/synthetic.yaml

# Persistent series such as yield levels: block null, BH, selection null, window 80
uv run python -m gulfstream.cli --config config/graph1/graph1_calibrated.yaml --source-config config/sources/synthetic.yaml

# Full Graph 1 with different sources
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/full_graph1.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --config config/graph1/full_graph1.yaml --source-config config/sources/parquet.yaml
uv run python -m gulfstream.cli --config config/graph1/full_graph1.yaml --source-config config/sources/duckdb_smoke.yaml
uv run python -m gulfstream.cli --config config/graph1/full_graph1.yaml --source-config config/sources/csv.yaml

# Graph 2 auto retrain (empty seed → heatmaps → merge until threshold / max_iter)
uv run python -m gulfstream.cli --config config/graph2/full_graph2.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph2 --config config/graph2/full_graph2.yaml --source-config config/sources/duckdb_smoke.yaml
uv run python -m gulfstream.cli --mode graph2 --config config/graph2/graph2_score_diff.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph2 --config config/graph2/graph2_score_factor.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph2 --config config/graph2/graph2_score_energy.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph2 --config config/graph2/graph2_score_mmd.yaml --source-config config/sources/synthetic.yaml

# Graph 2 interactive (stdin prompts for regime / features)
uv run python -m gulfstream.cli --config config/graph2/graph2_interactive.yaml --source-config config/sources/synthetic.yaml

# Classical hard-label detectors (Graph 1, detection_backend: classical)
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_kmeans.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_hdbscan.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_optics.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_hmm.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_jump_model.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_sticky_hdp_hmm.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_garch.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_ms_var.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_stochastic_vol.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/classical_change_in_covariance.yaml --source-config config/sources/synthetic.yaml

# Product: streaming / panel joint / uncertainty / export+events
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_streaming_expanding.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_panel_joint.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_panel_joint.yaml --source-config config/sources/faker.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_uncertainty_bands.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_export_events.yaml --source-config config/sources/synthetic.yaml

# Alternate candidate search (WBS / BOCPD / MOSUM / KCP)
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_wbs_search.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_bocpd_search.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_mosum_search.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_kcp_search.yaml --source-config config/sources/synthetic.yaml
```

Dimred options for Graph 1 / Graph 2 configs:


| Method                                           | Embedding emitted                                          |
| ------------------------------------------------ | ---------------------------------------------------------- |
| `pca` / `kpca` / `raw` / `dmd` / `tsne` / `umap` | classical / manifold embeddings                            |
| `ica`                                            | FastICA independent components (`rank`)                    |
| `fpca`                                           | functional PCA (smooth along feature axis, then PCA)       |
| `nelson_siegel`                                  | Nelson–Siegel β0/β1/β2 (level/slope/curvature) per date    |
| `diebold_li`                                     | Diebold–Li — NS with per-date λ grid search                |
| `dynamic_factor`                                 | statsmodels DynamicFactor scores (PCA fallback)            |
| `sparse_pca`                                     | sklearn SparsePCA components (`rank`, `sparse_pca_alpha`)  |
| `robust_pca`                                     | GoDec-style robust PCA scores (`rank`)                     |
| `autoencoder`                                    | torch MLP autoencoder latents (`rank`, `ae_epochs`)        |
| `bayesian_gmm`                                   | mixture responsibilities                                   |
| `hmm`                                            | posterior state probabilities                              |
| `kmeans`                                         | distances to cluster centers                               |
| `hdbscan`                                        | distances to HDBSCAN centroids (discovered `k`)            |
| `optics`                                         | distances to OPTICS centroids (discovered `k`)             |
| `msar`                                           | smoothed MSAR regime probabilities                         |
| `wasserstein`                                    | Wasserstein distances to cluster centroids (window→series) |
| `ruptures`                                       | distances to PELT/window/Dynp segment means                |
| `tft`                                            | TFT attention-vector embeddings (`rank` = hidden size)     |


TFT needs `lightning` and `pytorch-forecasting` (both installed); Model-based dimred methods read `algo.regimes` where relevant — HDBSCAN, OPTICS, Wasserstein, and ruptures-pelt can omit it; TFT uses `rank`. Curve-oriented methods: `nelson_siegel` / `fpca` / `dynamic_factor` treat feature columns as an ordered tenor grid when possible. `algo.ns_lambda` defaults to 0.7308 per year (`_nelson_siegel_dimred`, and `config/graph1/graph1_nelson_siegel_dimred.yaml`). Nelson–Siegel parses column names as maturities in years (`Y002p0`, `10Y`, `2.5y`); names that do not parse become 1..p years. 0.0609 is the per-month Diebold–Li value; use it only when the maturity grid is in months. An omitted or empty `ns_lambda` grid uses 0.7308. Post-information regime clustering is controlled by `metrics.regime_cluster_algorithms` (`kmeans`, `hdbscan`, or `optics`; default `kmeans`).

```bash
# Graph 1 with model-based dimred
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_hmm_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_kmeans_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_hdbscan_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_optics_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_ruptures_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_tft_dimred.yaml --source-config config/sources/synthetic.yaml

# Graph 1 with curve / ICA dimred
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_ica_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_fpca_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_nelson_siegel_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_dynamic_factor_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_diebold_li_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_sparse_pca_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_robust_pca_dimred.yaml --source-config config/sources/synthetic.yaml
uv run python -m gulfstream.cli --mode graph1 --config config/graph1/graph1_autoencoder_dimred.yaml --source-config config/sources/synthetic.yaml
```



### Source types

Source configs under `config/sources/` map to the following loaders:


| `type`      | Key parameters                                                                                                                                                                                                                                                 |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `synthetic` | `case`, `regimes`, `features`, `durations`, `regime_params`, `seed`                                                                                                                                                                                            |
| `faker`     | `kind` (`yields` default, or `hmm_panel`), `n_days` / `n_years`, `n_features`, `n_regimes`, `n_repeating`, `seed`, optional yield `sources`/`tenors`/`fx_pairs`; optional `generate_features` + `feature_generator` / `feature_generator_kwargs` (yields only) |
| `parquet`   | `path`, optional `create_if_missing`, `create_kind` (`faker_yields` | `jump` | `hmm_panel`); optional `generate_features` + `feature_generator` / kwargs                                                                                                       |
| `csv`       | `path`, `date_column`, optional `columns`, `sep`, `start_date`/`end_date`; optional `generate_features` + `feature_generator` / kwargs                                                                                                                         |
| `duckdb`    | `db_path`, `rate_table`, `sources`, `tenors`, `fx_pairs`, dates; optional `generate_features` + `feature_generator` / `feature_generator_kwargs`                                                                                                               |
| `sqlite`    | same shape as `duckdb`                                                                                                                                                                                                                                         |


When `generate_features` is true (or auto-enabled for rate/FX-style frames that do not already look like `f0`/`f1`/… columns), set `feature_generator` to a dotted callable path such as `gulfstream.data.feature_generation.generate_yield_features`. Pass non-default arguments under `feature_generator_kwargs`. Built-ins also include `identity_features`, `generate_ewma_features`, and `generate_panelyzer_features` (delegates to [panelyzer](https://github.com/FulgentMcGuffin/panelyzer) `feature_builder.create_features` with caching forced off; see `[config/features/ycs_panelyzer_subset.yaml](config/features/ycs_panelyzer_subset.yaml)`).

### Tutorial notebooks

For guided walkthroughs, see `[notebooks/](notebooks/)`. `01` / `02` use user-supplied yield-curve+FX or equity DuckDB data; `03` / `04` use a Faker HMM panel (in-memory or parquet); `05` uses the YCS DuckDB window with **panelyzer** expressions (**Parts A–B only**); `06` reuses `02`'s equity data on a smaller panel to exercise the opt-in `zscore` / `bkpt_selection` / `forecast` stages. Notebooks `01`–`04` walk the public API through the parts below (`05` stops after B; `06` has its own Parts A–D, see [Opt-in stages](#opt-in-stages-zscore--bkpt_selection--forecast)):


| Part | Focus                                                                                                             |
| ---- | ----------------------------------------------------------------------------------------------------------------- |
| A–C  | PCA / kPCA / DMD — Graph 1 + Graph 2                                                                              |
| D    | Search methods (`SearchMethod`: PELT / Binseg / BottomUp / WBS / BOCPD / MOSUM / KCP)                             |
| E    | Statistical tests (`StatTest`: energy / MMD / Hotelling / CUSUM / …)                                              |
| F    | ESS window hyperparameter                                                                                         |
| G    | Classical hard-label detectors (`detection_backend: classical`) + Graph 2                                         |
| H    | Classical models as soft dimred into `kernel_ruptures`                                                            |
| I    | TFT attention embeddings as dimred (+ optional Graph 2)                                                           |
| J    | Curve / ICA dimred (`nelson_siegel`, `fpca`, `dynamic_factor`, `ica`)                                             |
| K    | Product: uncertainty + CI ribbons, Excel export, NDJSON events, streaming, panel                                  |
| L    | Graph 2 retrain scores (`retrain.score_method`: `mse_on_diff`, `factor_residual`, `energy_split`, `mmd_split`, …) |
| —    | Comparison: covering + adjusted Rand index + breakpoint F1 (vs PCA; synthetic notebooks also vs ground truth)     |


Launch instructions and matching example YAMLs are in `[notebooks/README.md](notebooks/README.md)`. Notebook artifacts land under `outputs/notebooks/{ycs,equity,faker_hmm,parquet_hmm,ycs_panelyzer,opt_in_stages}/` (Part K → `…/product/`, Part L → `…/graph2_scores/`, `06`'s Graph 2 run → `…/opt_in_stages/graph2/`).

CLI / pipeline run outputs land under `outputs/metrics/` and `outputs/logs/`.

---



## Workflow

A single CLI entry loads data once, then dispatches to Graph 1 or Graph 2.

### Entry call path

```mermaid
flowchart TD
  cli["cli.main"] --> loadCfg["read_config_yaml --config"]
  cli --> loadSrc["load_features_from_source_yaml --source-config"]
  loadCfg --> mode{"--mode / retrain present?"}
  loadSrc --> mode
  mode -->|graph1| g1["run_graph1"]
  mode -->|graph2| g2["run_graph2"]
  g1 --> backend{"algo.detection_backend"}
  backend -->|kernel_ruptures| core["RFF + ruptures + tests"]
  backend -->|classical| clas["detectors hard labels"]
  core --> out1["outputs/metrics + gallery"]
  clas --> out1
  g2 --> out2["outputs/metrics + retrain heatmaps + gallery"]
```



The split between `--source-config` and `--config` is deliberate: one file chooses the series, the other chooses the detector and which post-run metrics to emit. You can point the same algo YAML at synthetic smoke data or a DuckDB window without touching code.

---



### Graph 1 — full regime detection

Graph 1 searches for breakpoints over the full series in one parameter-grid pass, then optionally scores and explains the result.

```mermaid
flowchart TB
  subgraph stageA ["Stage A — Core detection"]
    df["Feature DataFrame"] --> dimred["PCA / kPCA / raw"]
    dimred --> rff["Kernel feature map RFF"]
    rff --> rupt["Ruptures candidates"]
    rupt --> mmd["Stat tests (MMD / energy)"]
    mmd --> post["Post-process majority vote / min length"]
    post --> res["SegmentResults"]
  end

  subgraph stageB ["Stage B — Metrics and diagnostics"]
    res --> viz["Regime plots"]
    res --> insights["L2 heatmaps, distances, clustering"]
    res --> trees["Breakpoint hierarchy trees"]
    res --> exp["Explainability trees"]
    res --> trans["Transition matrices"]
    res --> robust["Robustness / persistence"]
    res --> stab["Stability ablations"]
  end
```




| Stage                  | What it does                                                                                                                                                                                                                                                                   | Why it exists                                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| **A — Core detection** | Reduce dimensions, map to a kernel feature space, propose breakpoints with ruptures (PELT / Binseg / BottomUp / WBS / BOCPD / MOSUM / KCP), accept/reject with `test.choice` (MMD / energy / …), then clean segments.                                                                        | Produce a single segmentation (`bkpts`, labels, hierarchy, stats) that is the baseline for everything else. |
| **B — Metrics**        | Plot regimes (optional CI ribbons), feature×regime insights, regime distances/clusters, hierarchy trees, decision-tree explanations, transition probabilities; optionally perturb HPs (robustness) or drop sources/tenors/windows (stability); optional Excel / NDJSON export. | Turn raw breakpoints into interpretable, stress-tested outputs under `outputs/metrics/`.                    |


Stage B is controlled by `metrics.plot` and by `robustness.enabled` / `stability.enabled` in YAML. `config/graph1/full_graph1.yaml` turns the deferred stages on; `default_core.yaml` keeps them off for faster smoke runs. Excel (`export.excel`) and NDJSON events (`events`) are written from `produce_all_metrics` even when plotting is off.

---



### Graph 2 — targeted retrain loop

Graph 2 does not define a separate detector. It wraps Graph 1's single-run path (`run_single_segmentation`) in an outer loop that focuses compute on poorly explained regimes.

```mermaid
flowchart LR
  seed["Seed regimes_df may be empty"] --> heat["feature x regime score heatmap"]
  heat --> pick["Select regime + features"]
  pick --> slice["run_single_segmentation on slice"]
  slice --> merge["Merge bkpts into hierarchy"]
  merge --> heat
```



In **auto mode** (`retrain.interactive: false`), the loop continues while the worst heatmap cell exceeds the stop rule and `iters < max_iter`. `retrain.threshold_mode` defaults to `absolute`: stop when that cell is at or below `retrain.threshold` (score units). `relative` stops when it is at or below `threshold × median(S)`, where `S` is the heatmap, so the cutoff scales with the scores. `config/graph2/full_graph2.yaml` ships `relative` and `1.25`; the commented block above those keys is the previous absolute cutoff. Each iteration picks the worst regime and its top-`num_worst_features`, reruns detection on that slice, merges the result, and refreshes the heatmap. The loop stops early if a slice yields no new breakpoints.

In **interactive mode** (`retrain.interactive: true`), the same steps run, but you choose the regime and features from stdin. Type `q`, `quit`, `exit`, or `stop` to finish.

#### Retrain score methods (`retrain.score_method`)

The heatmap is a pluggable **feature × regime** score (higher = refine first). Default `mse_to_mean` is the classical L2-to-regime-mean matrix. Under `threshold_mode: absolute`, `threshold` **is in the chosen score’s units** — retune when switching methods. Method-specific knobs go under `retrain.score`.


| `score_method`          | Measures                                          | Good for                             |
| ----------------------- | ------------------------------------------------- | ------------------------------------ |
| `mse_to_mean` (default) | Mean sq. residual to regime mean                  | Baseline / levels                    |
| `mad_to_median`         | Mean abs. residual to regime median               | Outliers / jumps                     |
| `mse_on_diff`           | MSE on first differences (`score.diff_order`)     | Drifting rates / log-prices          |
| `factor_residual`       | Within-regime PCA residual (`score.n_components`) | Panel co-movement (tenors / tickers) |
| `hotelling_within`      | Half-vs-half standardized mean-shift²             | Multivariate mean leftovers          |
| `cusum_intensity`       | Max |CUSUM| per feature (`score.cusum_k`)         | Remaining change evidence            |
| `energy_split`          | Max mid-window energy distance per feature        | Kernel-aligned; remaining breaks     |
| `mmd_split`             | Max mid-window RBF-MMD² per feature               | Closest to Graph 1 MMD tests         |


```yaml
retrain:
  score_method: mse_on_diff
  score: { diff_order: 1 }
  threshold_mode: absolute   # or relative (threshold × median cell)
  threshold: 0.01
  num_worst_features: 5
  max_iter: 10
```

Split scorers (`energy_split` / `mmd_split`) accept smoke-friendly knobs under `retrain.score`: `n_splits`, `min_side`, `max_rows`; MMD also supports `mmd_estimator` (`linear` | `biased` | `unbiased`, default `biased`) and optional fixed `gamma`.

Example configs: `config/graph2/full_graph2.yaml` (default L2), `graph2_score_diff.yaml`, `graph2_score_factor.yaml`, `graph2_score_energy.yaml`, `graph2_score_mmd.yaml`.


| Step         | Purpose                                                                                     |
| ------------ | ------------------------------------------------------------------------------------------- |
| Seed         | Start from nothing or from a prior Graph 1 export (`regimes_df`).                           |
| Heatmap      | Score which features / regimes look poorly explained under `score_method`.                  |
| Select       | Decide *where* and *on which columns* to spend another detection pass.                      |
| Slice detect | Reuse Graph 1 core on the selected time slice and feature subset only.                      |
| Merge        | Attach the slice hierarchy: shift indices to global time and add the deeper bounding break's level (0 at a series end) to each local level. Shift bkpts/stats the same way, then loop. |


Final results are built from the **merged** `processed_bkpts`, not the seed list. The driver then writes optional Excel/report output, runs `produce_all_metrics`, and generates an HTML gallery.

---



### How the two graphs relate

```mermaid
flowchart LR
  g1core["Graph 1 core path"] --> single["single_pass.run_single_segmentation"]
  single --> g2loop["Graph 2 outer loop"]
  g1full["Graph 1 full driver"] --> metrics["produce_all_metrics"]
  g2loop --> metrics
```



Graph 1 is the global search. Graph 2 is local refinement: it repeatedly calls the same single-segmentation primitive on troubled intervals until the retrain heatmap is good enough or the iteration budget is spent.

---



## Architecture

```text
gulfstream/
├── config/
│   ├── graph1/             # default_core, graph1_calibrated, full_graph1, classical_*, streaming/panel/export, …
│   ├── graph2/             # full_graph2, graph2_score_*, interactive
│   ├── features/           # panelyzer expression YAMLs (e.g. ycs_panelyzer_subset)
│   └── sources/            # synthetic, duckdb, parquet, csv, notebook_*, …
├── src/gulfstream/
│   ├── api.py              # Public programmatic façade
│   ├── cli.py              # Entry: load configs → dispatch mode
│   ├── common/             # frames, results, utils, options (enums), config (pydantic)
│   ├── data/               # source_loader, synth, feature_generation
│   ├── pipelines/          # graph1, graph2/, classical, single_pass, streaming, panel, _shared
│   │   └── hamilton/       # Apache Hamilton DAGs (segmentation, load_features)
│   ├── detection/          # algorithm, stat_tests, time_index, trees, hyperparams, postprocess, bkpt_selection
│   ├── dimred/             # dispatcher, classical/*, model_based/, density
│   ├── features/           # kernel_map, names
│   ├── metrics/            # evaluation, plots, regime_scores, regime_zscores, writers, uncertainty, …
│   ├── forecast/           # xgboost_forecast, tcn_forecast, stage (opt-in post-regime forecasting)
│   ├── ops/                # NDJSON run-event stream
│   └── detectors/          # kmeans, hmm, jump_model, sticky_hdp_hmm, garch, …
└── outputs/
    ├── metrics/            # PNGs, Excel, gallery.html
    ├── notebooks/          # Tutorial notebook artifacts
    └── logs/
```



### Layers


| Layer                 | Responsibility                                                                                                                                                              |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **API / CLI**          | `gulfstream.api` for programmatic use; CLI parses `--config`, `--source-config`, `--mode` and materializes `${IMG_DIR}` / `${LOG_DIR}`.                                       |
| **Config**              | Pydantic `Config` models + `StrEnum` options (`common/config.py`, `common/options.py`). YAML keys unchanged.                                                                  |
| **Data**                | Build a dated feature matrix from DuckDB/SQLite, parquet/CSV, or synthetic/faker generators. No detection logic.                                                              |
| **Pipelines**           | Mode orchestrators (`run_graph1` / `run_graph2`) plus classical backend helper, `single_pass`, streaming, and panel joint. Linear kernel core via Hamilton.                   |
| **Detection**           | Ruptures search (PELT / Binseg / BottomUp / WBS / BOCPD / MOSUM / KCP) + `test.choice` validation + hyperparams + postprocess; or classical hard-label detectors. Also opt-in `bkpt_selection` (elbow/LASSO breakpoint-count learning). |
| **Dimred / features**   | Classical and model-based embeddings; RFF / Nyström maps.                                                                                                                      |
| **Metrics**             | Evaluation (covering, F1, ARI, …), plots (incl. CI ribbons), Graph 2 `regime_scores`, opt-in `regime_zscores` (Mahalanobis z-vectors), Excel writers, uncertainty, robustness, stability. |
| **Forecast**            | Opt-in post-regime forecasting (`forecast.enabled`) — XGBoost lag-feature and TCN (`lightning.pytorch.LightningModule`) one-step-ahead forecasters.                           |
| **Ops**                 | NDJSON event stream for dashboards (`ops.events`).                                                                                                                             |
| **Detectors**           | Hard-label classical detectors (also reused as model-based dimred helpers).                                                                                                   |
| **Outputs**             | Timestamped `bkpt_tests_`* dirs under `outputs/metrics/`, notebook runs under `outputs/notebooks/`, logs under `outputs/logs/`.                                               |




### Key result type

Runs accumulate into `SegmentResults`: breakpoints (`bkpts`), invalid breakpoints, per-bkpt stats, hierarchy, labels, and optional `state_labels` (the detector's own state ids when a classical hard-label backend returns a sequence of the series length; kernel results leave it unset; `labels` stay contiguous run ids). Optional `persistence`, `low_confidence_bkpts`, `stability_score`, `bkpt_ci`, and `panel_support` come from deferred / product stages, plus optional `regime_zscores` and `forecast` from the opt-in `zscore` / `forecast` stages when you enable them (see [Opt-in stages](#opt-in-stages-zscore--bkpt_selection--forecast)).

### Config split

Algo configs (`config/graph1|graph2/*.yaml`) hold `algo`, `test`, `metrics`, and optional `robustness`, `stability`, `uncertainty`, `export`, `events`, `streaming`, `panel`, `zscore`, `bkpt_selection`, `forecast`, `retrain`, and `log` sections. Source configs (`config/sources/*.yaml`) describe only how to load or generate the feature DataFrame. That separation lets you reuse the same detector settings across synthetic smoke data and production DuckDB extracts without code changes.

Set `algo.detection_backend: [classical]` and `algo.regime_detection_algorithm: [kmeans|hmm|…]` for hard-label Graph 1 (see `config/graph1/classical_*.yaml`). Default is `kernel_ruptures`.

### Programmatic API

Import from the package root — all functions accept a pydantic `Config` or a plain params dict (validated via `coerce_params`):


| Function                                          | Role                                                                   |
| ------------------------------------------------- | ---------------------------------------------------------------------- |
| `load_features(source_yaml, project_root=…)`      | Load a dated feature matrix from a source YAML                         |
| `detect_regimes(df, config)`                      | Run full Graph 1 (grid driver; may write artifacts per `metrics.mode`) |
| `detect_regimes_incremental(df, config, state=…)` | One streaming Graph 1 step (expanding / rolling)                       |
| `detect_regimes_panel(df, config)`                | Per-group Graph 1 → consensus breakpoints (`panel_support`)            |
| `run_single_segmentation(df, config)`             | One Graph 1 pass in memory — used by Graph 2 and notebooks             |
| `refine_regimes(df, config, seed=…)`              | Run Graph 2; seed from `SegmentResults` or a `regimes_df`              |
| `seed_regimes_from_results(df, results)`          | Build Start/End/Regime table from Graph 1 output, plus `Stat` and `P Value` when that result stored them |
| `plot_regimes(df, results, variables=…)`          | Regime-shaded feature plots (optional CI ribbons from `bkpt_ci`)       |
| `regime_intervals(results, dates)`                | Start/End/Regime table from breakpoint hierarchy                       |


Typed option enums live in `gulfstream.common.options` (`SearchMethod`, `StatTest`, `DimredMethod`, `DetectionBackend`, `ClassicalDetector`, `RetrainScoreMethod`, …). YAML keys are unchanged; enums are optional in Python.

```python
from pathlib import Path

from gulfstream import (
    load_features,
    plot_regimes,
    refine_regimes,
    regime_intervals,
    run_single_segmentation,
    seed_regimes_from_results,
)
from gulfstream.common import utils
from gulfstream.common.options import SearchMethod, StatTest

root = Path(".")
params = utils.read_config_yaml(
    "config/graph1/default_core.yaml",
    img_dir=str(root / "outputs/metrics"),
    log_dir=str(root / "outputs/logs"),
)
params["test_num"] = 0  # single grid point for notebooks / quick runs

df = load_features("config/sources/synthetic.yaml", project_root=root)

# Graph 1 — fast single pass (no full grid)
res = run_single_segmentation(df, params)
regime_intervals(res, df["date"].to_list())

# Graph 1 — swap search / test knobs in Python
params_binseg = params.copy()
params_binseg["algo"] = {**params["algo"], "search_method": [SearchMethod.BINSEG]}
params_energy = params.copy()
params_energy["test"] = {**params["test"], "choice": [StatTest.ENERGY_DISTANCE]}

# Graph 2 — seed from Graph 1
g2 = utils.read_config_yaml(
    "config/graph2/full_graph2.yaml",
    img_dir=str(root / "outputs/metrics"),
    log_dir=str(root / "outputs/logs"),
)
refined = refine_regimes(df, g2, seed=res)
plot_regimes(df, refined or res, variables=["feature_0"], title="Regimes")
```

Prefer `import gulfstream` over pipeline internals (`run_graph1`, Hamilton nodes, etc.).

### Glossary


| Term                                           | Meaning                                                                                                      |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| **bkpt / bkpts**                               | Breakpoint index (row) in the dated feature frame                                                            |
| **dimred**                                     | Dimensionality reduction step before the kernel map                                                          |
| **RFF**                                        | Random Fourier Features approximating an RBF kernel                                                          |
| **MMD**                                        | Maximum Mean Discrepancy two-sample test                                                                     |
| **energy_distance**                            | Distribution-free two-sample test (no kernel bandwidth)                                                      |
| **hotelling_t2 / multivariate_cusum / ks_pca** | Parametric / score-based breakpoint tests (`test.choice`)                                                    |
| **mmd_linear**                                 | Gretton linear-time MMD² estimator                                                                           |
| **Dynp / PELT / Binseg / BottomUp / WBS / BOCPD / MOSUM / KCP** | Candidate breakpoint search (`algo.search_method`). Default is `dynp` |
| **detection_backend**                          | `kernel_ruptures` (default) or `classical` hard-label detectors                                              |
| **classical detector**                         | Hard-label method via `algo.regime_detection_algorithm` (k-means, HMM, jump_model, sticky_hdp_hmm, garch, …) |
| **ESS window**                                 | Data-driven MMD window from effective sample size (`test.window.method: ess`)                                |
| **streaming**                                  | Expanding/rolling incremental Graph 1 (`streaming.enabled`)                                                  |
| **panel joint**                                | Consensus breakpoints across series groups (`panel.enabled`)                                                 |
| **bkpt_ci**                                    | Calibrated index uncertainty band per breakpoint (`uncertainty.enabled`)                                     |
| **panel_support**                              | Fraction of panel groups agreeing on a consensus break (`panel.enabled`)                                     |
| **score_method**                               | Graph 2 feature×regime heatmap scorer (`retrain.score_method`)                                               |
| **covering / F1 / ARI**                        | Breakpoint-set metrics: interval covering, precision/recall/F1, adjusted Rand index                          |
| **regimes_df**                                 | Start/End/Regime(+ hierarchy) table used to seed Graph 2                                                     |
| **regime-aware z-score**                       | Mahalanobis z-vector whitened by per-regime (not global) covariance (`zscore.enabled`)                       |
| **bkpt_selection**                             | Opt-in elbow/LASSO learning of `algo.regimes` and `algo.max_breaks` from the data, before detection runs     |
| **forecast**                                   | Opt-in post-regime forecasting stage (`forecast.enabled`): XGBoost or TCN                                    |


---



## Statistical methods

Detection is configured under `algo` (search + dimred + backend) and `test` (validation for kernel_ruptures). Evaluation metrics are in `gulfstream.metrics.evaluation`.

### Detection backend (`algo.detection_backend`)


| Backend         | YAML value        | Notes                                         |
| --------------- | ----------------- | --------------------------------------------- |
| Kernel ruptures | `kernel_ruptures` | Default — RFF → ruptures → MMD/energy         |
| Classical       | `classical`       | Hard labels from `regime_detection_algorithm` |


```yaml
algo:
  detection_backend: [classical]
  regime_detection_algorithm: [kmeans]  # hmm | hdbscan | optics | jump_model | …
  regimes: [3]
```



### Classical regime detectors (`algo.regime_detection_algorithm`)

Hard-label path (`detection_backend: classical`). Each emits labels → breakpoints.


| Detector               | YAML value                 | Notes                                               |
| ---------------------- | -------------------------- | --------------------------------------------------- |
| k-means                | `kmeans`                   | Clustering on the feature matrix                    |
| HMM                    | `hmm`                      | Gaussian HMM (`hmm_emissions`, `regimes`, `hmm_n_init`) |
| Bayesian GMM           | `bayesian_gmm`             | Dirichlet-process mixture responsibilities → labels |
| HDBSCAN / OPTICS       | `hdbscan` / `optics`       | Density clustering                                  |
| MSAR                   | `msar`                     | Markov-switching AR on PC1                          |
| Ruptures / Wasserstein | `ruptures` / `wasserstein` | Segmentation / OT clustering                        |
| Jump model             | `jump_model`               | Temporal clustering + jump penalty λ                |
| Sticky HDP-HMM         | `sticky_hdp_hmm`           | Truncated sticky HDP-HMM (Fox κ, `hdp_fix_transitions`) |
| GARCH vol regimes      | `garch`                    | GARCH(1,1) σ̂_t → volatility regimes (`vol_labeling`) |
| MS-VAR                 | `ms_var`                   | Markov-switching VAR(1) (`ms_var_method`)           |
| Stochastic vol         | `stochastic_vol`           | EWMA / realised-vol proxy → vol regimes (`vol_labeling`) |
| Change-in-covariance   | `change_in_covariance`     | Rolling corr/cov path → loading/cov breaks          |


`algo.hmm_n_init` (default 1) is the number of Gaussian HMM fits for the `hmm` detector and for `dimred: hmm`. Start `i` is seeded with `algo.random_state + i` and the fit with the highest `score()` is kept. An omitted `random_state` with `hmm_n_init` 1 stays unseeded, which is today's single fit. An omitted seed with more than one restart uses seeds `0, 1, …`. `config/graph1/classical_hmm.yaml` sets `hmm_n_init: [5]` and `random_state: [42]`. On the manual Figure 11.1 series (seed 41, means A `[0, 0]`, B `[1.3, 0.6]`, C `[-0.4, 1.4]`, σ 0.8) that fit returns three breaks.

`algo.hdp_fix_transitions` (default false) applies to `sticky_hdp_hmm`. When false, EM updates the transition matrix (`params="stmc"`). When true, that matrix stays at the sticky prior drawn for the fit (`params="smc"`, the `t` update omitted). Start probabilities, means, and covariances are still updated.

`algo.ms_var_method` (default `hamilton`) applies to `ms_var`. `hamilton` fits a Markov-switching VAR(1) on the leading principal components, `y_t | y_{t-1}, s_t ~ N(c_s + A_s y_{t-1}, Σ_s)`, by EM with a Hamilton filter and a Kim smoother. `stacked_hmm` keeps the previous diagonal Gaussian HMM on stacked lags. `ms_var_lags` applies only to `stacked_hmm`; the Hamilton fit is always lag 1.

#### Exporting the MS-VAR fit

`algo.ms_var_export_model` (default `[False]`) applies to `ms_var` with `hamilton`. When true, `SegmentResults.regime_model` (`api.detect_regimes`) holds the fit, with `method: ms_var_hamilton`:

- `state_ids`: final state ids, as they appear in `state_labels`. `transitions`, `last_probabilities`, `intercepts`, `coefficients` and `covariances` use that order.
- `transitions`: one-step matrix in `state_ids` order, rows sum to 1. It is per row of the input, so a daily input gives a daily matrix.
- `last_probabilities`: smoothed state probabilities on the last row. They equal the Hamilton filter there and use no data after it.
- `present`, `raw_to_state`, `loglik`, `n_obs`, `n_pc`.

Dwell smoothing can drop a state; its row is removed and the others renormalised. `fallback` true means EM failed (or `n` is below the EM minimum), and `transitions` and `last_probabilities` are `None`. Graph 2 (`api.refine_regimes`) drops the model, because refinement re-segments slices and the matrix no longer describes the result. With `stacked_hmm` or the flag off, `regime_model` is `None`.

`algo.vol_labeling` (default `quantile`) applies to `garch` and `stochastic_vol`. `quantile` cuts `log σ̂_t` at equal-count thresholds. `hmm` fits a K-state Gaussian HMM on that series (K is `regimes`, at least 2 for stochastic volatility) and uses the Viterbi path before dwell smoothing. `config/graph1/classical_garch.yaml` and `classical_stochastic_vol.yaml` set `vol_labeling: [hmm]`.

```yaml
# examples
algo:
  detection_backend: [classical]
  regime_detection_algorithm: [jump_model]
  regimes: [3]
  jump_penalty: [5.0]

algo:
  detection_backend: [classical]
  regime_detection_algorithm: [ms_var]
  regimes: [2]
  ms_var_method: [hamilton]   # stacked_hmm: diagonal HMM on lagged PCs
  ms_var_lags: [1]
  ms_var_n_pc: [3]

algo:
  detection_backend: [classical]
  regime_detection_algorithm: [garch]
  regimes: [2]
  vol_labeling: [quantile]   # hmm: K-state HMM on log sigma

algo:
  detection_backend: [classical]
  regime_detection_algorithm: [stochastic_vol]
  regimes: [2]
  sv_window: [20]
  vol_labeling: [quantile]

algo:
  detection_backend: [classical]
  regime_detection_algorithm: [change_in_covariance]
  regimes: [2]
  cic_window: [40]
```

Configs: `config/graph1/classical_*.yaml`.

### Search (`algo.search_method`)


| Method                    | YAML value | Notes                                                                    |
| ------------------------- | ---------- | ------------------------------------------------------------------------- |
| Dynamic programming       | `dynp`     | Default. Exact segmentation for a fixed break count (`ruptures.Dynp`). This is what a one-break `pelt` recursion did before the search fix |
| PELT                      | `pelt`     | Penalty search. With one requested break, keeps the largest cost reduction |
| Binary segmentation       | `binseg`   | Greedy top-down splits                                                    |
| Bottom-up                 | `bottomup` | Agglomerative merge of segments                                           |
| Wild Binary Segmentation  | `wbs`      | Fryzlewicz WBS — random-interval CUSUM (good for close breaks)            |
| Bayesian Online CPD       | `bocpd`    | Adams–MacKay online run-length posterior peaks                           |
| MOSUM (moving-sum)        | `mosum`    | Eichinger–Kirch two-window mean-shift scan; local-maxima candidates       |
| Kernel change-point (KCP) | `kcp`      | Exact kernel DP segmentation (`ruptures.KernelCPD`) — multiple breaks/pass |


Until the search fix, the default `pelt` recursion with one requested break was a single-split `ruptures.Dynp` (`min_size`, `jump=5`). That path is now `search_method: dynp`, the default in `AlgoConfig`, `workflow/defaults.py`, and `config/graph1/default_core.yaml`. Shipped Graph 1 configs that meant the old behaviour say `dynp`. `config/graph1/graph1_ruptures_dimred.yaml` still sets `ruptures_algorithm: [pelt]`; that key is the classical ruptures detector, not `algo.search_method`.

The ruptures cost runs on the mapped segment, not the reduced frame. An RBF `gamma_method` (`median`, `sk_scale`, …) is that heuristic on the segment passed to ruptures. When `feature_map_approx_method` is not `raw` and `ruptures_kernel_params` is omitted, the cost kernel is `linear` (ℓ2 on the feature map). An explicit `ruptures_kernel_params` entry is kept; the shipped Graph 1 configs set RBF and therefore still use an RBF cost, with γ taken from the mapped segment.

RFF and Nyström take their sampler seed from the first `algo.random_state`. Mapping `i > 0` uses `SEEDS[i % len(SEEDS)] + random_state`, where `SEEDS` is `41, 42, 100, 200, 500`. The library default of `algo.random_state` is `[42]`, so a config that omits the key is seeded. An explicit empty list `random_state: []` leaves those maps unseeded, which is the old default. In a reproducible workflow the workflow seed replaces an empty list. Every shipped config under `config/graph1/` and `config/graph2/` sets `algo.random_state: [42]` (configs that already named a seed keep it).

`algo.num_mappings` (default `[1]`) draws that many RFF or Nyström maps. `find_and_test_bkpts` concatenates them column-wise for the ruptures search, so an ℓ2 cost is the sum of the per-mapping costs and the chosen split minimises the average. The bandwidth heuristic is computed on that concatenated slice. The two-sample test, including `mmd_ts` on `mapped_df_diffs[0]`, uses mapping 0 only. `raw` always emits one map. With `num_mappings: [1]` the search frame is that single map.

`algo.regimes` is the number of states for classical detectors and for model-based dimred (k-means, HMM, and the others whose rank method is `regimes`). It does not cap the kernel search. `algo.max_breaks` (default empty) is that cap: the frontier search keeps the lowest p-value and then the highest statistic, and stops once that many breaks are accepted. An empty or omitted list leaves the search uncapped. `0` accepts nothing. `late_algo_param_combos` still yields one case per listed `regimes` count, and also one case per listed `max_breaks` value. A model-based dimred that already looped `regimes` is paired with its own count.

`majority_voting` drops a breakpoint when either neighbouring regime is shorter than `algo.min_regime_length`. The default `include_last_regime: [false]` holds the open tail to that minimum, so a short final regime drops the last breakpoint (a 10-row tail with `min_regime_length: 20` is removed). `include_last_regime: [true]` keeps that breakpoint when the only short piece is the open tail. A tail that meets the minimum is kept either way. Interior short regimes are still dropped. Shipped configs under `config/graph1/` and `config/graph2/` set `[false]`. `nopost_processing` leaves the detected breakpoints unchanged. `entropy`, `neighbor_comparison`, `interval_overlap`, `interval_overlap_efficient`, and `lag_interval` have no algorithm; `coerce_params` raises `ValueError` if a config names one.

```yaml
algo:
  search_method: [dynp]      # or [pelt] | [wbs] | [bocpd] | [binseg] | [bottomup] | [mosum] | [kcp]
  wbs_n_intervals: [200]     # WBS only
  random_state: [42]
  # bocpd_hazard: [0.01]     # BOCPD only — expected run length ≈ 1/hazard
  # bocpd_threshold: [0.4]   # posterior mass on run length 0
  # bocpd_max_run: [200]     # truncate run-length support
  # mosum_bandwidth: [25]    # MOSUM only — fixed two-window scan width
  # mosum_threshold: [null]  # MOSUM only — default: robust median + MAD
  # recursive_n_bkps: [5]    # let MOSUM/WBS/BOCPD/KCP propose >1 candidate per split
```

Configs: `config/graph1/graph1_wbs_search.yaml`, `config/graph1/graph1_bocpd_search.yaml`,
`config/graph1/graph1_mosum_search.yaml`, `config/graph1/graph1_kcp_search.yaml`.

### Tests (`test.choice`)


| Test                 | YAML value           | Notes                                                |
| -------------------- | -------------------- | ---------------------------------------------------- |
| MMD (no time series) | `mmd_no_ts`          | Default                                              |
| MMD (time series)    | `mmd_ts`             | Tests the first-difference feature map (`mapped_df_diffs`); other choices stay on the level series |
| MMD (permutation)    | `mmd_perm`           | Permutation-based p-value                            |
| Unbiased MMD         | `mmd_unbiased`       | U-statistic MMD estimator                            |
| Linear-time MMD      | `mmd_linear`         | Gretton O(n) paired MMD²                             |
| Energy distance      | `energy_distance`    | No RBF bandwidth; good when kernel tuning is awkward |
| Hotelling T²         | `hotelling_t2`       | Two-sample mean test (auto-PCA if high-dim)          |
| Multivariate CUSUM   | `multivariate_cusum` | Crosier MCUSUM of whitened residuals                 |
| KS on PCA scores     | `ks_pca`             | Kolmogorov–Smirnov on leading pooled PCA scores. The reported p-value is Bonferroni, `min(1, k * min_p)`, over the `k` components tested |


```yaml
test:
  choice: [hotelling_t2]   # or [ks_pca] | [multivariate_cusum] | [mmd_linear]
```

Hotelling / CUSUM / KS-PCA automatically project to a few PCs when the feature
map is high-dimensional relative to the window size (e.g. default RFF).

### Permutation null (`test.permutation`)

Accepted on `TestConfig` and copied onto every `test_param_combos` yield.
The default reproduces today's i.i.d. row shuffle. `_permutation_test` runs a
circular block permutation when `scheme` is `block`: each replicate draws an
offset `r` in `[0, L)`, rotates the pooled `[left; right]` rows by `r`, cuts
consecutive blocks (a short tail block when `L` does not divide `n`), shuffles
those blocks, then splits at the left-window length. A replicate whose left-hand
rows are exactly one of the two original windows is drawn again (at most 32
times), so an aligned offset cannot leave a mean shift intact. `test_breakpoint` passes `scheme` and `block_length` into every permutation
test (`mmd_no_ts`, `mmd_ts`, `mmd_perm`, `mmd_unbiased`, `mmd_linear`,
`energy_distance`, `multivariate_cusum`). Hotelling T² and KS-PCA ignore the
setting. The default `iid` scheme keeps the historical row shuffle. When the
resolved `L` leaves fewer than 8 blocks in the pooled sample
(`ceil(n / L) < 8`, counting a short tail as its own block), a warning is
logged once per test and length: power is limited and `test.window` should
be raised. The i.i.d. scheme does not warn.

| Field | Default | Values |
| ----- | ------- | ------ |
| `scheme` | `iid` | `iid` (independent rows), `block` (circular blocks) or `ar1` (parametric AR(1) bootstrap) |
| `block_length` | `auto` | positive integer, or `auto` (the AR(1) integrated autocorrelation time `ceil((1 + rho) / (1 - rho))` at a one-sided 95% bound on the average bias-corrected lag-1 autocorrelation of the two demeaned windows, clipped to `[1, n/4]`; when that bound is at least 0.8 the length is at least 16) |
| `on_few_blocks` | `warn` | `warn` (log only) or `widen` (when the unclipped auto length exceeds `n/4`, or the pooled sample has fewer than 8 blocks, `test_breakpoint` grows both test windows and the sample size symmetrically inside the segment until 8 blocks fit or the nearer segment edge is reached; the final window is logged once, and the warning stays if the edge comes first) |

`test.n_permutations` (default `null`) is the reshuffle count. `null` means 50,
or 100 for `mmd_perm`, raised to `max(default, ceil(2 / alpha) - 1)` so
`1 / (N + 1)` is strictly below `significance_level`. With
`multiple_testing: bh` the same unset count is raised further to
`max(default, ceil(M / alpha) - 1)`, where `M` is the most candidates the
recursion can test, so the rank-1 Benjamini–Hochberg line `alpha / M` is
attainable. An explicit integer is
used as given. If that integer leaves `1 / (N + 1)` at or above
`significance_level`, a warning is logged once per test, count, and alpha.
Hotelling T² and KS-PCA do not use the count and do not warn. Robustness and
uncertainty drop a `significance_level` perturbation when that floor is not
strictly below the perturbed level for any configured permutation test, and
log the drop once. Hotelling T² and KS-PCA keep every perturbed level.

```yaml
test:
  permutation:
    scheme: iid          # or block, ar1
    block_length: auto   # or a positive integer, used when scheme is block
    on_few_blocks: warn  # or widen, used when scheme is block
```

### Multiple testing (`test.multiple_testing`)

Accepted on `TestConfig` and copied onto every `test_param_combos` yield.
The default `none` keeps each candidate's own accept/reject decision.
`bh` collects every tested candidate and its p-value inside
`find_and_test_bkpts`, then applies `fdr_control_breakpoints` at
`significance_level` before the final breakpoint list is returned. Candidates
Benjamini–Hochberg rejects are recorded in `invalid_bkpts`. BH does not
remove the bias from testing the search's own best split: each segment still
nominates that one split, and its p-value is computed on the same rows that
selected it. The correction only filters the returned lists. A candidate the
search did not already accept is not promoted. Sample splitting (choosing the
split on one sample and testing it on another) is not implemented. An unset
`n_permutations` is raised, as described above, so a fully separated break is
not dropped only because `1 / (N + 1)` sits above `alpha / M`.

| Field | Default | Values |
| ----- | ------- | ------ |
| `multiple_testing` | `none` | `none` or `bh` |

```yaml
test:
  multiple_testing: none   # or bh
  n_permutations: null     # or a positive integer; null is raised, an integer is not
```

### Selection null (`test.selection_null`)

Accepted on `TestConfig` and copied onto every `test_param_combos` yield. The default `none` keeps today's p-values. `search` makes each permutation replicate in `find_and_test_bkpts` permute the rows of the whole current segment (same `test.permutation` scheme; the `block` length is resolved on the observed segment), re-run the one-break search on the permuted search frame (`min_size=10`, same search method, l2 cost even when the observed search uses RBF), and compute the statistic at that replicate's own best split with the same lag, window and sample rules. The p-value is `(1 + #{S_rep >= S_obs}) / (N + 1)`, a max-statistic null. It costs one search per replicate; the total replicate time is logged once per run. `mmd_ts` is not supported (falls back to `none` with a warning).

| Field | Default | Values |
| ----- | ------- | ------ |
| `selection_null` | `none` | `none` or `search` |

### Statistical caveats

These limits are discussed in `Gulfstream-Manual.pdf`, Chapter 18, and in the manual sections cited below. The config fields that address them are documented in the permutation and multiple-testing sections above.

**Autocorrelation** (manual §8.6). The default `test.permutation.scheme: iid` shuffles rows. On a persistent series that shuffle breaks the dependence, so a permutation test can reject a true null. `config/graph1/graph1_calibrated.yaml` is the recommended starting point for those inputs (yield levels and other persistent series): it is `default_core.yaml` with `algo.random_state: [42]`, `test.permutation` `scheme: block`, `block_length: auto` and `on_few_blocks: widen`, `test.multiple_testing: bh`, `test.selection_null: search`, `test.window` 80, `test.sample_size` `num_samples` 80, and `algo.min_regime_length` 20. The test keeps at most `num_samples` rows on each side of a split, so the sample has to match the window: 40 was clipping a window of 80 down to an 80-row pool. Two sides of 80 are 160 rows, and that pool still leaves at least 8 blocks when the auto length floors at 16 (ρ bound at least 0.8, `ceil(160 / 16) = 10`). It reduces false breaks on persistent series; it does not remove them. Measured on held-out seeds that no setting was tuned on (AR(1) ρ 0.7, 600 × 2, depth 1, `test_calibrated_yaml_held_out_false_break_rate_and_power`): with no break, seeds 100–139, `graph1_calibrated.yaml` reports a break in 3/40 series against 34/40 for `default_core.yaml`; with both columns shifted by +1.5 at row 300, seeds 100–114, it finds a break within 20 rows of 300 in 13/15. On i.i.d. N(0, 1) noise (600 × 2, seeds 200–299, raw map, `mmd_no_ts`, window 40) `selection_null: search` reports 8/100 against 16/100 for `none`. Expect a few percent of false breaks, not the nominal 5% per test. `default_core.yaml` stays the i.i.d. smoke config. `scheme: block` with `block_length: auto` uses circular blocks of length `ceil((1 + rho) / (1 - rho))`, clipped to `[1, n/4]`. `rho` is a one-sided 95% upper bound on the average lag-1 autocorrelation of the first column on each side of the split, after that side's mean is removed and the AR(1) lag-1 bias `(1 + 3 rho) / n` is added on that window. When that bound is at least 0.8, the length is at least 16. A mean shift at the split does not count as persistence. Each replicate rotates the pooled rows by a fresh offset in `[0, L)` before the cut. A replicate that reassembles either original window on the left is drawn again, so the aligned-offset atom does not count as a null outcome. When that length leaves fewer than 8 blocks, a warning is logged once per test and length that power is limited and `test.window` should be raised. Hotelling T² and KS-PCA do not use this null. At AR(1) ρ 0.95 (about 10 independent observations in a 400-row pooled sample) even `on_few_blocks: widen` rejects a true null in about 11–14 % of series at α = 0.05 (`warn`: 25 %), and no block length or lag gap fixes it; treat ρ ≥ 0.95 as outside the calibrated range for `block`. `scheme: ar1` instead simulates, per replicate, a zero-mean Gaussian AR(1) per column (ρ = 95 % upper bound of the window-averaged lag-1, clipped to `[0, 0.99]`; marginal sd of the pooled sample) and tests the original split on it. At ρ 0.95 it rejects a true null in 6.3 % of series (seeds 300–599, `widen`: 14.3 %), at the price of power (acceptance 18 % at a 1.0σ shift, 52 % at 2.0σ). `block_length` and `on_few_blocks` are ignored, and `selection_null: search` still uses the i.i.d. row shuffle.

**Selection bias** (manual §8.6). `find_and_test_bkpts` nominates the search's own best split and tests that split on the same rows. `test.selection_null: search` (see the section above) addresses this directly: each permutation replicate re-runs the search and takes the statistic at its own best split, so the p-value is a max-statistic null. With `auto` block length it uses a longer, bias-bounded block (`_bias_bounded_block_length`: `ceil(2ρ/(1−ρ²)/0.3)`, at least the plain auto length, at most n/4) because the plain length understates the window-mean variance of a persistent series. Replicates use the l2 cost, and when the observed split is at least `window + lag` from both segment edges, replicate splits must be too. `test.multiple_testing: bh` (Benjamini–Hochberg via `fdr_control_breakpoints`) only filters that list: a candidate the search did not already accept is not promoted, and BH does not remove the bias from testing the chosen split. Sample splitting is not implemented. The default `none` keeps each candidate's own decision.

**Regime transition plots** (manual §15.5). The distance and tree galleries are similarity heuristics, titled "Distance-similarity matrix" (`exp(-gamma * distance)`, rows normalised) and "Tree leaf-mass matrix" (the shallow-tree leaf-mass distribution repeated on every row). A classical run that carries `state_labels` also writes an empirical transition matrix: consecutive label counts, including stays, row-normalised. A state with no successor keeps a unit self-transition so every row sums to 1. The kernel path leaves `state_labels` unset and does not write that matrix.

**Permutation floor** (manual §8.3). A permutation p-value cannot be smaller than `1 / (N + 1)`. `test.n_permutations: null` uses 50 (100 for `mmd_perm`) and raises that count so the floor is strictly below `significance_level`; with `multiple_testing: bh` the unset count is raised further so the floor is at most `alpha / M`. An explicit count is not raised. When that count leaves the floor at or above alpha, a warning is logged once per test, count, and alpha. Robustness and uncertainty drop a `significance_level` perturbation that no configured permutation test can attain. Hotelling T² and KS-PCA ignore the count.

Other settings added with the same fixes, each documented in its own section: `algo.hmm_n_init`, `algo.hdp_fix_transitions`, `algo.ms_var_method`, `algo.vol_labeling`, `algo.ns_lambda` (default 0.7308 per year), `algo.include_last_regime` (default false), `algo.num_mappings` (maps above 1 are concatenated for the search), `uncertainty.bootstrap_scheme`, `retrain.threshold_mode`, and `retrain.score.mmd_estimator` (default `biased`). `zscore.method: mixture` whitens with the law of total covariance (within-regime covariance plus the between-regime term). `covering_metric` is length-weighted best Jaccard; `containment_metric` keeps the previous overlap score.

### Window hyperparameters (`test.window`)


| Method        | YAML                                                      | Notes                                    |
| ------------- | --------------------------------------------------------- | ---------------------------------------- |
| Fixed         | `method: user_specified`, `window: 40`                    | Default in `default_core.yaml`           |
| Fixed         | `method: user_specified`, `window: 80`                    | `graph1_calibrated.yaml`, with `num_samples: 80` so each side keeps the window. A block length of 16 then leaves at least 8 blocks on the 160-row pool |
| ESS heuristic | `method: ess`, `ess_fraction`, `min_window`, `max_window` | Lag-1 ρ on the PCA frame when lag selection built one, otherwise the dimred frame; a missing or short frame stays at window 40 |


```yaml
test:
  window:
    - method: ess
      ess_fraction: 0.25
      min_window: 20
      max_window: 100
```



### Evaluation metrics


| Metric              | Function                                             | Use                                                          |
| ------------------- | ---------------------------------------------------- | ------------------------------------------------------------ |
| Recovery rate       | `recovery_rate`                                      | Fraction of true breaks recovered                            |
| Hausdorff distance  | (internal; used in robustness/stability)             | Set distance between breakpoint lists                        |
| Covering            | `covering_metric`                                    | Length-weighted best Jaccard `|A ∩ A'| / |A ∪ A'|` between segmentations |
| Containment         | `containment_metric`                                 | Former covering: length-weighted best `|A ∩ A'| / |A|`        |
| Breakpoint F1       | `breakpoint_precision_recall_f1`                     | Precision / recall / F1 with day tolerance                   |
| Adjusted Rand index | `adjusted_rand_index` / `adjusted_rand_index_labels` | Agreement between two labelings (bkpts→labels or raw labels) |
| V-measure / NMI     | `v_measure` / `normalized_mutual_info` (+ `_labels`) | Homogeneity/completeness and normalised MI                   |
| Temporal Hamming    | `temporal_hamming` / `temporal_hamming_labels`       | Annotation error after optimal label permutation             |
| FDR on candidates   | `fdr_control_breakpoints`                            | Benjamini–Hochberg keep/reject over breakpoint p-values      |


```python
from gulfstream.metrics.evaluation import (
    adjusted_rand_index,
    adjusted_rand_index_labels,
    fdr_control_breakpoints,
    normalized_mutual_info,
    temporal_hamming,
    v_measure,
)

ari = adjusted_rand_index(baseline.bkpts, other.bkpts, length=n)
vm = v_measure(baseline.bkpts, other.bkpts, n)["v_measure"]
nmi = normalized_mutual_info(baseline.bkpts, other.bkpts, n)
ham = temporal_hamming(baseline.bkpts, other.bkpts, n)["annotation_error"]
fdr = fdr_control_breakpoints(candidates, pvalues, alpha=0.05)
```

Notebooks compare runs with `covering_metric`, `breakpoint_precision_recall_f1`, and `adjusted_rand_index` (vs a PCA baseline; synthetic HMM notebooks also score against ground-truth breaks).

### Product features


| Feature                 | Config / API                                       | Notes                                                                               |
| ----------------------- | -------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Streaming Graph 1       | `streaming.enabled` / `detect_regimes_incremental` | Expanding or rolling windows; optional `lock_prefix` for confirmed breaks           |
| Panel joint breakpoints | `panel.enabled` / `detect_regimes_panel`           | Per-group segmentation → majority / intersection / union consensus; `panel_support` |
| Uncertainty bands       | `uncertainty.enabled` → `SegmentResults.bkpt_ci`   | Default sources are robustness HP ensembles and a Hansen (2000) profile band on the mapped search frame (critical value 5.94 at 90% and 7.35 at 95%, linearly interpolated). A baseline break outside its profile band is low-confidence. `bootstrap` stays available. `bootstrap_scheme: within_regime` (default) resamples inside each baseline regime and keeps those regimes in order, so those replicates contain the baseline break by construction; `circular` wraps the whole series. `profile_variance: long_run` (default) multiplies the profile noise variance by `(1 + rho) / (1 - rho)`, `rho` the residual lag-1 autocorrelation at the best split clipped to [0, 0.98] (stored as `_uncertainty.profile_lrv_factor` per break); `iid` is the plain residual variance |
| CI ribbon overlays      | `metrics.plot_ci_ribbons` (default true)           | Shaded index bands on regime plots from `bkpt_ci`                                   |
| Excel export            | `export.excel`                                     | Breakpoints / CI / PanelSupport / Meta sheets; optional `path` or `dir`+`filename`  |
| JSON event stream       | `events`                                           | NDJSON lines (`run_started`, `breakpoint_confirmed`, `run_complete`, …)             |


```yaml
streaming:
  enabled: true
  mode: expanding   # or rolling
  step: 80
  min_history: 200
  lock_prefix: true

panel:
  enabled: true
  groupby: source   # source | tenor | columns
  combine: majority
  min_group_frac: 0.5

uncertainty:
  enabled: true
  sources: [robustness, profile]   # bootstrap is optional; within_regime contains the baseline break by construction
  level: 0.9
  n_bootstrap: 8
  bootstrap_block: 20
  bootstrap_scheme: within_regime   # or circular (whole-series wrap)
  profile_variance: long_run        # or iid (plain residual variance)

metrics:
  plot_ci_ribbons: true   # shade bkpt_ci bands on regime plots

export:
  excel:
    enabled: true
    # path: outputs/run.xlsx   # optional full path
    dir: null                  # optional; defaults under metrics.dir
    filename: bkpt_export.xlsx # optional

events:
  enabled: true
  # path: outputs/events.ndjson
  dir: null
  filename: events.ndjson
  append: false
```

```python
from gulfstream import detect_regimes, detect_regimes_incremental, detect_regimes_panel

res = detect_regimes(df, params)                    # respects streaming/panel flags
res, state = detect_regimes_incremental(df, params) # one streaming step
res = detect_regimes_panel(df, params)              # joint panel consensus
# res.bkpt_ci[b] -> (lo, hi); res.panel_support[b] -> fraction of groups
```

Configs: `config/graph1/graph1_streaming_expanding.yaml`, `graph1_panel_joint.yaml`, `graph1_uncertainty_bands.yaml`, `graph1_export_events.yaml`.

### Opt-in stages (`zscore` / `bkpt_selection` / `forecast`)

Three more config sections, all **disabled by default** — enabling one never changes what a
plain `detect_regimes()` / `refine_regimes()` call does today. Ported from an internal
`represent` prototype and rewritten to gulfstream's polars/pydantic conventions; see
`notebooks/06_opt_in_stages_workflow.ipynb` for a full before/after walkthrough on real
equity data.


| Section | Stage | Wired into | Notes |
| ------- | ----- | ---------- | ----- |
| `zscore` | Regime-aware Mahalanobis z-vectors (`gulfstream.metrics.regime_zscores`) | `pipelines._shared.produce_all_metrics` | `method`: `pooled` (default) / `covariance_aware` / `mixture` (within plus between-regime covariance) / `mahalanobis_weights` |
| `bkpt_selection` | Elbow / LASSO breakpoint-count learning (`gulfstream.detection.bkpt_selection`) | Top of `run_graph1` / `run_graph2`, before detection runs | Writes `algo.regimes` (count + 1, the state count) and `algo.max_breaks` (the learned break count, the kernel-search cap) |
| `forecast` | Post-regime forecasting (`gulfstream.forecast`) | `pipelines._shared.produce_all_metrics` | `method`: `xgboost` (single target) or `tcn` (all feature columns, `lightning.pytorch.LightningModule`) |


```yaml
zscore:
  enabled: true
  method: pooled       # covariance_aware | mixture | pooled | mahalanobis_weights
  reg: 1.0e-8           # ridge shrinkage for regime covariances

bkpt_selection:
  enabled: true
  method: elbow        # elbow | lasso
  k_max: 10
  nu: 0.05              # elbow sensitivity — larger favors fewer breakpoints

forecast:
  enabled: true
  method: xgboost       # xgboost | tcn
  target: my_feature_col  # xgboost only; defaults to the first feature column
  future_steps: 10
  xgboost:
    n_lags: 30
    n_estimators: 100
  tcn:
    seq_length: 30
    num_channels: [25, 25, 25, 25, 25, 25, 25]
    max_epochs: 20
```

```python
from gulfstream import detect_regimes, refine_regimes

params = {**base_params, "bkpt_selection": {"enabled": True, "method": "elbow", "k_max": 8}}
res = detect_regimes(df, params)  # algo.regimes learned from the data before detection runs

g2_params = {**base_params, "zscore": {"enabled": True}, "forecast": {"enabled": True, "method": "xgboost", "target": "f0"}}
refined = refine_regimes(df, g2_params, seed=res)
refined.regime_zscores  # {"method": "pooled", "z": ndarray, "row_scores": ndarray, "reg": ...}
refined.forecast        # {"method": "xgboost", "metrics": {...}, "future": ndarray, ...}
```

**Return value:** when the detection grid has exactly one combination,
`detect_regimes()` returns that combination's result, so enabled `zscore` /
`forecast` are set on it, the same fields `refine_regimes()` carries. A wider
grid still returns the single-pass result, which does not carry those fields.
`bkpt_selection` is unaffected, since it acts before detection runs.

`bkpt_selection` writes the learned state count into `algo.regimes` and the
learned break count into `algo.max_breaks` before detection. Classical
detectors use `algo.regimes` as the state count. Kernel search
(`find_and_test_bkpts`) accepts at most `max_breaks` breaks, in order of
p-value then statistic, and stops the recursion there.

New dependencies: `xgboost`, `pytorch-tcn`.

### Roadmap (suggested next)


| Level   | Candidates                                                                                                                                                                                                                |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Search  | Seeded / wild binary segmentation 2.0 (SBS)                                                                                                                                                                              |
| Tests   | Classifier two-sample test (C2ST); Cramér–von Mises; block-bootstrap MMD; Wasserstein / Sinkhorn two-sample                                                                                                               |
| Product | Live tick / websocket ingest adapters; alert hooks when a new break is confirmed; conformal coverage calibration on synthetic holdouts; multi-resolution streaming (coarse→fine); Graph 2 warm-start from streaming state |
| Ops     | Deterministic replay of streaming runs; latency / cost budgets per step                                                                                                                                                   |


