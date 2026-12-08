"""Templates built from the YAML configurations that ship with the repo.

Rather than inventing a second set of defaults, the app reads ``config/graph1``,
``config/graph2``, and ``config/sources`` and offers them as starting points.
Every template is therefore one that already runs, and new ones appear simply by
adding a YAML file — no GUI change needed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from gulfstream.common.config import Config
from gulfstream.workflow.bundle import (
    DataSourceSpec,
    StageKind,
    StageSpec,
    Workflow,
)

#: Human titles for the shipped configs, keyed by filename stem.
_TITLES: dict[str, str] = {
    "default_core": "Standard detection",
    "graph1_calibrated": "Calibrated detection for persistent series",
    "full_graph1": "Standard detection with robustness checks",
    "full_graph2": "Detection plus iterative refinement",
    "graph1_bocpd_search": "Bayesian online change-point search",
    "graph1_wbs_search": "Wild binary segmentation search",
    "graph1_mosum_search": "Moving-window (MOSUM) search",
    "graph1_kcp_search": "Kernel change-point search",
    "graph1_streaming_expanding": "Step-by-step replay through time",
    "graph1_panel_joint": "Joint detection across groups",
    "graph1_uncertainty_bands": "Detection with uncertainty bands",
    "graph1_export_events": "Detection with an event feed",
    "classical_hmm": "Hidden Markov model regimes",
    "classical_kmeans": "k-means clustering regimes",
    "classical_garch": "GARCH volatility regimes",
    "classical_ms_var": "Markov-switching VAR regimes",
    "classical_jump_model": "Jump model regimes",
    "classical_sticky_hdp_hmm": "Sticky HDP-HMM regimes",
    "classical_hdbscan": "HDBSCAN clustering regimes",
    "classical_optics": "OPTICS clustering regimes",
    "classical_stochastic_vol": "Stochastic volatility regimes",
    "classical_change_in_covariance": "Change-in-covariance regimes",
    "graph2_interactive": "Refinement, choosing regimes by hand",
    "graph2_score_mmd": "Refinement ranked by MMD",
    "graph2_score_energy": "Refinement ranked by energy distance",
    "graph2_score_diff": "Refinement ranked on period-to-period changes",
    "graph2_score_factor": "Refinement ranked by unexplained factor movement",
    "synthetic": "Synthetic test data",
    "faker": "Generated curve panel",
    "notebook_faker_hmm": "Generated hidden-Markov panel",
    "notebook_parquet_hmm": "Generated hidden-Markov panel (saved to Parquet)",
    "csv": "CSV file",
    "parquet": "Parquet file",
    "duckdb": "DuckDB database",
    "duckdb_smoke": "DuckDB database (short window)",
    "sqlite": "SQLite database",
    "notebook_ycs": "Yield curve data from DuckDB",
    "notebook_ycs_panelyzer": "Yield curve data with panelyzer features",
}


@dataclass(frozen=True)
class Preset:
    """A ready-made starting point drawn from a shipped config file."""

    name: str
    description: str
    config_path: Path
    kind: StageKind
    has_retrain: bool

    def __str__(self) -> str:  # shown in list widgets that ignore the data role
        return self.name


@dataclass(frozen=True)
class SourcePreset:
    """A ready-made data source drawn from ``config/sources``."""

    name: str
    description: str
    path: Path


def _title(path: Path) -> str:
    return _TITLES.get(path.stem, path.stem.replace("_", " ").capitalize())


def _describe_config(raw: dict[str, Any]) -> str:
    algo = raw.get("algo") or {}
    backend = _first(algo.get("detection_backend")) or "kernel_ruptures"
    parts: list[str] = []
    if backend == "classical":
        model = _first(algo.get("regime_detection_algorithm")) or "?"
        parts.append(f"Classical model: {str(model).replace('_', ' ')}")
    else:
        parts.append(
            f"Search: {str(_first(algo.get('search_method')) or 'dynp').upper()}"
        )
        test = _first((raw.get("test") or {}).get("choice")) or "mmd_no_ts"
        parts.append(f"test {str(test).replace('_', ' ')}")
    parts.append(f"signals via {str(_first(algo.get('dimred')) or 'pca').upper()}")
    if raw.get("retrain") is not None:
        parts.append("with refinement")
    for section, label in (
        ("robustness", "robustness"),
        ("stability", "stability"),
        ("uncertainty", "uncertainty"),
        ("streaming", "streaming"),
        ("panel", "panel"),
    ):
        if (raw.get(section) or {}).get("enabled"):
            parts.append(label)
    return " · ".join(parts)


def _describe_source(raw: dict[str, Any]) -> str:
    kind = str(raw.get("type", "?"))
    bits = [kind]
    for key in ("path", "db_path"):
        if raw.get(key):
            bits.append(Path(str(raw[key])).name)
    if raw.get("start_date"):
        bits.append(f"{raw['start_date']} to {raw.get('end_date', 'now')}")
    if raw.get("generate_features"):
        generator = str(raw.get("feature_generator", "")).rsplit(".", 1)[-1]
        bits.append(
            f"features via {generator}" if generator else "with feature building"
        )
    return " · ".join(bits)


def _first(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a shipped config, neutralising the ``${IMG_DIR}`` placeholders."""
    text = path.read_text(encoding="utf-8-sig")
    text = re.sub(r"\$\{[A-Z_]+\}", "", text)
    raw = yaml.safe_load(text) or {}
    return raw if isinstance(raw, dict) else {}


def config_root(project_root: Path | None = None) -> Path:
    """The repo's ``config`` directory, if it can be found."""
    if project_root is not None:
        candidate = Path(project_root) / "config"
        if candidate.is_dir():
            return candidate
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "config"
        if (candidate / "sources").is_dir():
            return candidate
    return Path("config")


def list_presets(project_root: Path | None = None) -> list[Preset]:
    """Every algorithm template found under ``config/graph1`` and ``config/graph2``."""
    root = config_root(project_root)
    presets: list[Preset] = []
    for folder, kind in (
        (root / "graph1", StageKind.GRAPH1),
        (root / "graph2", StageKind.GRAPH2),
    ):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.yaml")):
            try:
                raw = _read_yaml(path)
            except Exception:
                continue
            presets.append(
                Preset(
                    name=_title(path),
                    description=_describe_config(raw),
                    config_path=path,
                    kind=kind,
                    has_retrain=raw.get("retrain") is not None,
                )
            )
    presets.sort(key=lambda p: (p.kind != StageKind.GRAPH1, p.name))
    return presets


def list_source_presets(project_root: Path | None = None) -> list[SourcePreset]:
    """Every data-source template found under ``config/sources``."""
    folder = config_root(project_root) / "sources"
    if not folder.is_dir():
        return []
    out: list[SourcePreset] = []
    for path in sorted(folder.glob("*.yaml")):
        try:
            raw = _read_yaml(path)
        except Exception:
            continue
        out.append(SourcePreset(_title(path), _describe_source(raw), path))
    return out


def apply_preset(workflow: Workflow, preset: Preset) -> Workflow:
    """Return a copy of ``workflow`` running the template's configuration."""
    raw = _read_yaml(preset.config_path)
    raw.setdefault("metrics", {}).pop("dir", None)
    raw.setdefault("log", {}).pop("dir", None)
    params = Config.model_validate(raw).to_params()

    updated = workflow.model_copy(deep=True)
    graph1_params = {k: v for k, v in params.items() if k != "retrain"}
    updated.stage(StageKind.GRAPH1).config = StageSpec(
        kind=StageKind.GRAPH1, config=graph1_params
    ).config
    updated.stage(StageKind.GRAPH1).enabled = True

    graph2 = updated.stage(StageKind.GRAPH2)
    graph2.config = StageSpec(kind=StageKind.GRAPH2, config=params).config
    graph2.enabled = preset.has_retrain
    updated.meta.name = preset.name
    return updated


def apply_source_preset(workflow: Workflow, preset: SourcePreset) -> Workflow:
    """Return a copy of ``workflow`` reading the template's data source."""
    updated = workflow.model_copy(deep=True)
    updated.source = DataSourceSpec.model_validate(_read_yaml(preset.path))
    updated.refresh_fingerprints()
    return updated


def export_to_cli_yaml(workflow: Workflow, directory: str | Path) -> list[Path]:
    """Write CLI-compatible ``source.yaml`` and per-stage config files.

    Lets a workflow built in the app be handed to someone who runs
    ``python -m gulfstream.cli``.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written = [target / "source.yaml"]
    written[0].write_text(
        yaml.safe_dump(workflow.resolved_source(), sort_keys=False), encoding="utf-8"
    )
    for stage in workflow.active_stages():
        path = target / f"config_{stage.kind}.yaml"
        path.write_text(
            yaml.safe_dump(
                workflow.resolved_stage_config(
                    stage, metrics_dir="outputs/metrics", log_dir="outputs/logs"
                ),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        written.append(path)
    return written
