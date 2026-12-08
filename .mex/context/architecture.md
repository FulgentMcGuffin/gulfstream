---
name: architecture
description: How the major pieces of this project connect and flow. Load when working on system design, integrations, or understanding how components interact.
triggers:
  - "architecture"
  - "system design"
  - "how does X connect to Y"
  - "integration"
  - "flow"
edges:
  - target: context/stack.md
    condition: when specific technology details are needed
  - target: context/decisions.md
    condition: when understanding why the architecture is structured this way
  - target: context/conventions.md
    condition: when understanding how code is organized within the architecture
  - target: patterns/run-pipeline.md
    condition: when learning how the architecture flows during a pipeline run
  - target: patterns/add-data-source.md
    condition: when integrating a new data source into the feature loading pipeline
  - target: patterns/add-detection-backend.md
    condition: when adding a new detection algorithm to the backend system
# Broad overview: keep this empty unless a claim depends on a few specific symbols.
# Entry shape: { node: "function:<tier-1-id>", fingerprint: "mh:64:<hex>" }
grounds_to: []
last_updated: 2026-12-08
---

# Architecture

<!-- Read broad, ground tight. Architecture usually grounds sparsely. When a
     specific symbol is worth navigating to, use this inline form:
```markdown
[`someFunction()`](mex://function:<tier-1-id>)
```
-->

## System Overview

User (CLI, notebook, or desktop GUI) → `gulfstream.api` (public entry point) → feature loading (Hamilton dataflow) → pipeline routing (Graph 1 or Graph 2) → dimensional reduction (PCA/HMM/etc) → candidate detection (ruptures/classical) → statistical testing (MMD/energy-distance) → postprocessing (robustness/stability/uncertainty) → results (`SegmentResults`) → metrics/plots/export (YAML config controls stage activation) → artifacts on disk (`outputs/` directory).

The desktop front end sits strictly *above* that line: `gulfstream.gui` edits a workflow document, `gulfstream.workflow.runner` executes it in a child process, and the runner calls only `gulfstream.api`. Nothing in the pipeline knows a GUI exists.

## Key Components

- **`gulfstream.api`** — Public API wrapper ([`detect_regimes()`](mex://function:2521f28706291a83b43c9d661bdff330), [`refine_regimes()`](mex://function:ca1c08dc68434e0924e2510f36b0cada)) that coerces dicts to Config, routes to Graph 1 or Graph 2, handles both kernel_ruptures and classical backends
- **Hamilton dataflows** (`gulfstream.pipelines.hamilton`) — Feature loading from YAML sources and single-pass segmentation; owns the Feature × Sample matrix construction and signature validation
- **Graph 1 pipeline** (`gulfstream.pipelines.graph1`) — One-shot detection: feature preprocessing → dimred → candidate search → statistical testing → postprocessing stages (robustness, stability, uncertainty, export)
- **Graph 2 pipeline** (`gulfstream.pipelines.graph2`) — Iterative refinement: builds feature×regime score heatmap, selects worst regime/features, re-runs Graph 1 on slice, merges breakpoints, repeats until convergence or max_iter
- **Configuration** (`gulfstream.common.config`) — Pydantic v2 Config object with nested sub-configs (AlgoConfig, TestConfig, MetricsConfig, RetrainConfig) that can be loaded from YAML or passed as dicts
- **Detection backends** (`gulfstream.detectors`) — Kernel ruptures (PELT/Binseg/etc + MMD/energy-distance test) vs classical (k-means, HMM, GARCH, MS-VAR, etc.) with pluggable statistical tests
- **Breakpoint-count selection** (`gulfstream.detection.bkpt_selection`) — Elbow-method and LASSO-path candidate-count selection, additive to the WBS/BOCPD threshold search in `gulfstream.detection.search`. Wired into both graphs: `run_graph1` and `run_graph2` call `apply_bkpt_selection` before detection when `bkpt_selection.enabled` is set, and the learned state count is written onto `algo.regimes` and the learned break count onto `algo.max_breaks`
- **Regime-aware z-scores** (`gulfstream.metrics.regime_zscores`) — Mahalanobis whitening z-vectors (per-regime, mixture, and pooled variants) over a segmentation's `bkpts`. Wired into both graphs through `produce_all_metrics` (`evaluate_regime_zscores`) when `zscore.enabled` is set. Graph 1 copies that section onto each grid case; Graph 2 passes the full params into the same call
- **Forecasting** (`gulfstream.forecast`) — XGBoost lag-feature and TCN (`pytorch-tcn` + Lightning) one-step-ahead forecasters. Wired into both graphs through `produce_all_metrics` (`evaluate_forecast`) when `forecast.enabled` is set, on the same path as the z-scores
- **Workflow documents** (`gulfstream.workflow`) — `bundle` (the `.gsflow.yaml` model: inlined source, per-stage `Config`, seed, fingerprints), `defaults` (a *runnable* starting config — a bare `Config` has no kernel params and detects nothing), `materialize` (bundle → run folder of CLI-compatible YAML), `runner` (the sole executor; also the `gulfstream-replay` entry), `protocol` (NDJSON messages over stdout/stdin), `history` (`run.json` records, provenance, pruning). Imports without Qt.
- **Desktop GUI** (`gulfstream.gui`) — `spec` (a `FieldSpec` per `Config` path; the coverage test makes this exhaustive), `widgets` (spec → control, incl. the sweep editor for list-valued grid fields), `document` (binds one workflow to the UI; mirrors settings across stages, keeps `retrain` on Graph 2 and `forecast` on the last stage), `pages`, `runctl` (QProcess + protocol), `results` (matplotlib Qt chart, tables, gallery), `presets` (templates read from the shipped `config/**/*.yaml`), `theme`

## External Dependencies

- **Polars** — feature matrices and segmentation DataFrames; preferred over pandas for performance and expressiveness
- **Ruptures** — PELT/Binseg/BottomUp/WBS/BOCPD candidate search algorithm; used in kernel_ruptures backend
- **scikit-learn** — classical detectors (k-means, SparsePCA), dimred (PCA, tSNE, UMAP), statistical tests (energy_distance)
- **PyTorch + Lightning** — TFT attention embeddings and optional deeplearning-based dimred methods
- **Hamilton** — orchestrates feature loading and segmentation DAGs; any data transformation logic lives here
- **Panelyzer** — expression-based feature engineering (optional, for DSL-driven column definitions)
- **DuckDB/Parquet** — data source options for loading feature matrices from various file formats

## What Does NOT Exist Here

- No web API or HTTP server — this is a Python library, CLI, and local desktop app; web wrappers belong in a separate service
- No database persistence — all state is in-memory or on disk as YAML/CSV/Parquet/Excel/JSON; no ORM
- No authentication or access control — assumes trusted execution environment (end-user scripts or internal tools)
- No real-time streaming inference — streaming mode builds expanding windows, not live online updates
- No distributed computing — all pipelines run single-process; parallelization (if needed) is caller's responsibility
