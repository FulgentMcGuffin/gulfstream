"""Typed configuration models for gulfstream pipelines.

YAML still uses the same keys; pydantic validates them and coerces bare
scalars into one-element lists where the grid semantics require lists.
Pipeline internals continue to consume plain dicts via ``Config.to_params()``.
Runtime-only state (Excel writers, image dirs, counters) lives on ``RunContext``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gulfstream.common.options import (
    BkptSelectionMethod,
    BootstrapScheme,
    ClassicalDetector,
    DetectionBackend,
    DimredMethod,
    FeatureMapApprox,
    ForecastMethod,
    GammaMethod,
    HyperparamMethod,
    MetricsMode,
    MsVarMethod,
    MultipleTesting,
    OnFewBlocks,
    PermutationScheme,
    PostProcessing,
    ProfileVariance,
    RankSelection,
    RecursiveMethod,
    RegimeClusterAlgorithm,
    RetrainScoreMethod,
    RetrainThresholdMode,
    SearchMethod,
    SelectionNull,
    StatTest,
    VolLabeling,
    ZScoreMethod,
)

#: Sentinel meaning "pick sensible columns once the data is loaded".
AUTO_FEATURES = "__auto__"


def resolve_auto_features(
    params: dict[str, Any],
    feature_columns: Sequence[str],
    *,
    n_plot: int = 3,
    n_explain: int = 5,
) -> dict[str, Any]:
    """Replace the ``__auto__`` sentinel in ``metrics`` with real column names.

    Callers that load data before running (CLI, workflow runner) apply this so
    downstream stages always see concrete columns. Mutates and returns ``params``.
    """
    metrics = params.setdefault("metrics", {})
    cols = list(feature_columns)
    for key, count in (
        ("features_to_plot", n_plot),
        ("explainability_features", n_explain),
    ):
        current = metrics.get(key)
        if not current or current == [AUTO_FEATURES] or current == AUTO_FEATURES:
            metrics[key] = cols[: min(count, len(cols))]
    return params


def _as_list(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, list):
        return v
    return [v]


class AlgoConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    dimred: list[DimredMethod | str] = Field(default_factory=lambda: [DimredMethod.PCA])
    rank_selection_method: list[RankSelection | str] = Field(
        default_factory=lambda: [RankSelection.EXPLAINED_VARIANCE]
    )
    threshold: list[float] = Field(default_factory=lambda: [0.9])
    rank: list[int] = Field(default_factory=list)
    recursive_method: list[RecursiveMethod | str] = Field(
        default_factory=lambda: [RecursiveMethod.FULL]
    )
    depth: list[int] = Field(default_factory=lambda: [1])
    search_method: list[SearchMethod | str] = Field(
        default_factory=lambda: [SearchMethod.DYNP]
    )
    detection_backend: list[DetectionBackend | str] = Field(
        default_factory=lambda: [DetectionBackend.KERNEL_RUPTURES]
    )
    regime_detection_algorithm: list[ClassicalDetector | str] = Field(
        default_factory=list
    )
    feature_map_approx_method: list[FeatureMapApprox | str] = Field(
        default_factory=lambda: [FeatureMapApprox.RFF]
    )
    feature_map_kernel_params: list[dict[str, Any]] = Field(default_factory=list)
    kpca_kernel_params: list[dict[str, Any]] = Field(default_factory=list)
    num_features: list[int] = Field(default_factory=lambda: [50])
    num_mappings: list[int] = Field(default_factory=lambda: [1])
    ruptures_kernel_params: list[dict[str, Any]] = Field(default_factory=list)
    post_processing_method: list[PostProcessing | str] = Field(
        default_factory=lambda: [PostProcessing.MAJORITY_VOTING]
    )
    min_regime_length: list[int] = Field(default_factory=lambda: [20])
    include_last_regime: list[bool] = Field(default_factory=lambda: [False])
    entropy_window: list[int] = Field(default_factory=list)
    regimes: list[int] = Field(default_factory=list)
    max_breaks: list[int] = Field(default_factory=list)
    dmd_stride: list[int] = Field(default_factory=list)
    dmd_rolling_window: list[int] = Field(default_factory=list)
    tsne_perplexity: list[float] = Field(default_factory=list)
    tsne_n_iter: list[int] = Field(default_factory=list)
    umap_num_neighbors: list[float] = Field(default_factory=list)
    umap_min_dist: list[float] = Field(default_factory=list)
    umap_metric: list[str] = Field(default_factory=list)
    random_state: list[int] = Field(default_factory=lambda: [42])
    hmm_n_init: list[int] = Field(default_factory=list)
    hdp_fix_transitions: list[bool] = Field(default_factory=lambda: [False])
    ms_var_method: list[MsVarMethod | str] = Field(
        default_factory=lambda: [MsVarMethod.HAMILTON]
    )
    ms_var_export_model: list[bool] = Field(default_factory=lambda: [False])
    vol_labeling: list[VolLabeling | str] = Field(
        default_factory=lambda: [VolLabeling.QUANTILE]
    )
    ica_max_iter: list[int] = Field(default_factory=list)
    ns_lambda: list[float] = Field(default_factory=list)
    ns_maturities: list[float] = Field(default_factory=list)
    factor_order: list[int] = Field(default_factory=list)
    df_maxiter: list[int] = Field(default_factory=list)
    fpca_smooth_window: list[int] = Field(default_factory=list)
    wbs_n_intervals: list[int] = Field(default_factory=list)
    wbs_threshold: list[float | None] = Field(default_factory=list)
    bocpd_hazard: list[float] = Field(default_factory=list)
    bocpd_threshold: list[float] = Field(default_factory=list)
    bocpd_max_run: list[int | None] = Field(default_factory=list)
    mosum_bandwidth: list[int] = Field(default_factory=list)
    mosum_threshold: list[float | None] = Field(default_factory=list)

    @field_validator(
        "dimred",
        "rank_selection_method",
        "threshold",
        "rank",
        "recursive_method",
        "depth",
        "search_method",
        "detection_backend",
        "regime_detection_algorithm",
        "feature_map_approx_method",
        "num_features",
        "num_mappings",
        "post_processing_method",
        "min_regime_length",
        "include_last_regime",
        "entropy_window",
        "regimes",
        "max_breaks",
        "dmd_stride",
        "dmd_rolling_window",
        "tsne_perplexity",
        "tsne_n_iter",
        "umap_num_neighbors",
        "umap_min_dist",
        "umap_metric",
        "random_state",
        "hmm_n_init",
        "hdp_fix_transitions",
        "ms_var_method",
        "ms_var_export_model",
        "vol_labeling",
        "ica_max_iter",
        "ns_lambda",
        "ns_maturities",
        "factor_order",
        "df_maxiter",
        "fpca_smooth_window",
        "wbs_n_intervals",
        "wbs_threshold",
        "bocpd_hazard",
        "bocpd_threshold",
        "bocpd_max_run",
        "mosum_bandwidth",
        "mosum_threshold",
        mode="before",
    )
    @classmethod
    def coerce_list(cls, v: Any) -> list:
        return _as_list(v)

    @model_validator(mode="after")
    def classical_requires_detector(self) -> AlgoConfig:
        backends = [str(b) for b in self.detection_backend]
        if DetectionBackend.CLASSICAL in backends or "classical" in backends:
            if not self.regime_detection_algorithm:
                raise ValueError(
                    "algo.detection_backend includes 'classical' but "
                    "algo.regime_detection_algorithm is empty."
                )
        return self


class PermutationConfig(BaseModel):
    """Permutation null for breakpoint tests (``test.permutation``).

    ``scheme: iid`` is the historical row shuffle. ``block`` requests a circular
    block permutation; ``block_length`` is a positive integer or ``"auto"``.
    """

    model_config = ConfigDict(extra="allow")

    scheme: PermutationScheme = PermutationScheme.IID
    block_length: int | Literal["auto"] = "auto"
    on_few_blocks: OnFewBlocks = OnFewBlocks.WARN

    @field_validator("scheme", "on_few_blocks", mode="before")
    @classmethod
    def normalise_scheme(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("block_length", mode="before")
    @classmethod
    def normalise_block_length(cls, v: Any) -> Any:
        if v is None or v == "":
            return "auto"
        if isinstance(v, str):
            text = v.strip().lower()
            if text == "auto":
                return "auto"
            if text.isdigit():
                return int(text)
            return v
        if isinstance(v, bool):
            raise ValueError("block_length must be a positive integer or 'auto'")
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    @field_validator("block_length")
    @classmethod
    def block_length_is_auto_or_positive(cls, v: int | str) -> int | str:
        if v == "auto" or (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
            return v
        raise ValueError("block_length must be a positive integer or 'auto'")


class TestConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    choice: list[StatTest | str] = Field(default_factory=lambda: [StatTest.MMD_NO_TS])
    lag: list[dict[str, Any]] = Field(default_factory=list)
    window: list[dict[str, Any]] = Field(default_factory=list)
    sample_size: list[dict[str, Any]] = Field(default_factory=list)
    significance_level: list[float] = Field(default_factory=lambda: [0.05])
    permutation: PermutationConfig = Field(default_factory=PermutationConfig)
    n_permutations: int | None = Field(
        default=None,
        description="Permutation count. None keeps 50 (100 for mmd_perm), raised "
        "so 1 / (N + 1) is below the significance level.",
    )
    multiple_testing: MultipleTesting = Field(
        default=MultipleTesting.NONE,
        description="Cross-candidate correction. none keeps each test's own "
        "decision. bh applies Benjamini–Hochberg to every tested candidate.",
    )

    selection_null: SelectionNull = Field(
        default=SelectionNull.NONE,
        description="Null for the split the search chose. none keeps today's "
        "p-values. search permutes the whole segment and re-runs the one-break "
        "search on every replicate (max-statistic null).",
    )

    @field_validator("choice", "significance_level", mode="before")
    @classmethod
    def coerce_list(cls, v: Any) -> list:
        return _as_list(v)

    @field_validator("multiple_testing", "selection_null", mode="before")
    @classmethod
    def normalise_multiple_testing(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("n_permutations", mode="before")
    @classmethod
    def normalise_n_permutations(cls, v: Any) -> Any:
        if v is None or v == "":
            return None
        if isinstance(v, bool):
            raise ValueError("n_permutations must be a positive integer or null")
        if isinstance(v, str):
            text = v.strip().lower()
            if text in {"", "none", "null"}:
                return None
            if text.isdigit():
                return int(text)
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    @field_validator("n_permutations")
    @classmethod
    def n_permutations_positive(cls, v: int | None) -> int | None:
        if v is None:
            return None
        if isinstance(v, int) and not isinstance(v, bool) and v >= 1:
            return v
        raise ValueError("n_permutations must be a positive integer or null")

    @field_validator("lag", "window", "sample_size", mode="before")
    @classmethod
    def coerce_param_blocks(cls, v: Any) -> list:
        if v is None:
            return []
        if isinstance(v, dict):
            return [v]
        return list(v)


class MetricsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    mode: MetricsMode | str = MetricsMode.WRITE
    dir: str | None = None
    plot: bool = True
    plot_ci_ribbons: bool = True
    num_samples: int = 100
    num_features: int = 5
    num_components: int = 3
    num_shap: int = 5
    num_top_features_for_distances: int = 5
    requested_features_for_distances: list[str] = Field(default_factory=list)
    explainability_features: list[str] | dict[str, Any] | str = Field(
        default_factory=lambda: ["__auto__"]
    )
    features_to_plot: list[str] | str = Field(default_factory=lambda: ["__auto__"])
    warn_threshold: float = 0.5
    exp_tree_accuracy: list[float] = Field(default_factory=lambda: [0.9])
    exp_tree_bps_decimals: bool = False
    developer_mode: bool = False
    regime_cluster_algorithms: list[RegimeClusterAlgorithm | str] = Field(
        default_factory=lambda: [RegimeClusterAlgorithm.KMEANS]
    )
    image_dir: str | None = None

    @field_validator("exp_tree_accuracy", "regime_cluster_algorithms", mode="before")
    @classmethod
    def coerce_list(cls, v: Any) -> list:
        return _as_list(v)

    @field_validator("features_to_plot", "explainability_features", mode="before")
    @classmethod
    def coerce_features(cls, v: Any) -> Any:
        if v is None:
            return ["__auto__"]
        if isinstance(v, str):
            return [v]
        return v


class LogConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    dir: str | None = None
    level: str = "INFO"


class RobustnessConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    perturbations: dict[str, Any] = Field(default_factory=dict)
    match_tolerance: int = 5
    low_persistence_threshold: float = 0.5


class StabilityConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    leave_one_source_out: bool = True
    leave_one_tenor_out: bool = True
    time_windows: dict[str, Any] = Field(default_factory=dict)
    match_tolerance: int = 5
    stability_floor: float = 0.5


class StreamingConfig(BaseModel):
    """Incremental / expanding Graph 1 (``streaming`` YAML section)."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    mode: str = "expanding"  # expanding | rolling
    step: int = 50
    min_history: int = 150
    window: int = 250  # rolling only
    lock_prefix: bool = True
    match_tolerance: int = 5


class PanelConfig(BaseModel):
    """Joint breakpoints across a panel of series groups (``panel`` section)."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    groupby: str = "source"  # source | tenor | columns
    combine: str = "majority"  # majority | intersection | union
    min_group_frac: float = 0.5
    match_tolerance: int = 5
    groups: list[list[str]] = Field(default_factory=list)


class UncertaintyConfig(BaseModel):
    """Calibrated uncertainty bands on breakpoints (``uncertainty`` section).

    ``sources`` defaults to robustness perturbations and a Hansen profile
    band. ``bootstrap`` stays available. ``bootstrap_scheme: within_regime``
    replicates contain the baseline break by construction.
    """

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    sources: list[str] = Field(default_factory=lambda: ["robustness", "profile"])
    level: float = 0.9
    match_tolerance: int = 5
    n_bootstrap: int = 8
    bootstrap_block: int = 20
    bootstrap_scheme: BootstrapScheme = BootstrapScheme.WITHIN_REGIME
    profile_variance: ProfileVariance = ProfileVariance.LONG_RUN


class ExcelExportConfig(BaseModel):
    """Optional workbook export for breakpoints / CI / panel support."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    # Optional overrides — defaults resolve under metrics.dir / image_dir.
    path: str | None = None
    dir: str | None = None
    filename: str | None = None


class ExportConfig(BaseModel):
    """Artifact export knobs (``export`` YAML section)."""

    model_config = ConfigDict(extra="allow")

    excel: ExcelExportConfig = Field(default_factory=ExcelExportConfig)


class EventsConfig(BaseModel):
    """Dashboard-friendly NDJSON event stream (``events`` YAML section)."""

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    path: str | None = None
    dir: str | None = None
    filename: str | None = None
    append: bool = True


class ZScoreConfig(BaseModel):
    """Regime-aware Mahalanobis z-vectors, opt-in post-processing (``zscore`` section).

    Disabled by default — Graph 1 / Graph 2 execution is unchanged unless
    ``enabled: true`` is set. See :mod:`gulfstream.metrics.regime_zscores`.
    """

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    method: ZScoreMethod | str = ZScoreMethod.POOLED
    reg: float = 1e-8


class BkptSelectionConfig(BaseModel):
    """Elbow / LASSO breakpoint-count learning, opt-in pre-processing (``bkpt_selection`` section).

    Disabled by default. When enabled, overrides ``algo.regimes`` (state
    count) and ``algo.max_breaks`` (kernel-search cap) before the detection
    grid runs. See :mod:`gulfstream.detection.bkpt_selection`.
    """

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    method: BkptSelectionMethod | str = BkptSelectionMethod.ELBOW
    k_max: int = 10
    nu: float = 0.05


class XGBoostForecastConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    n_lags: int = 30
    train_split: float = 0.8
    n_estimators: int = 100


class TCNForecastConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    seq_length: int = 30
    num_channels: list[int] = Field(default_factory=lambda: [25] * 7)
    kernel_size: int = 2
    dropout: float = 0.2
    learning_rate: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 20
    train_split: float = 0.8


class ForecastConfig(BaseModel):
    """Post-regime forecasting, opt-in post-processing (``forecast`` section).

    Disabled by default. Fits on the full series (not per-regime). See
    :mod:`gulfstream.forecast`.
    """

    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    method: ForecastMethod | str = ForecastMethod.XGBOOST
    target: str | None = None  # XGBoost only; None -> first feature column
    future_steps: int = 10
    xgboost: XGBoostForecastConfig = Field(default_factory=XGBoostForecastConfig)
    tcn: TCNForecastConfig = Field(default_factory=TCNForecastConfig)


class RetrainConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    interactive: bool = False
    features: list[str] | dict[str, Any] | str = Field(
        default_factory=lambda: ["__auto__"]
    )
    num_worst_features: int = 5
    # absolute: max S > threshold. relative: max S > threshold * median(S).
    threshold_mode: RetrainThresholdMode = RetrainThresholdMode.ABSOLUTE
    threshold: float = 0.01
    max_iter: int = 10
    regimes_df: Any = None
    # Feature×regime heatmap used to pick the next retrain slice.
    # Threshold is in the chosen score's units — retune when switching methods.
    score_method: RetrainScoreMethod | str = RetrainScoreMethod.MSE_TO_MEAN
    score: dict[str, Any] = Field(default_factory=dict)


class Config(BaseModel):
    """Top-level algo YAML configuration."""

    model_config = ConfigDict(extra="allow")

    algo: AlgoConfig = Field(default_factory=AlgoConfig)
    test: TestConfig = Field(default_factory=TestConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    log: LogConfig = Field(default_factory=LogConfig)
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)
    panel: PanelConfig = Field(default_factory=PanelConfig)
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    zscore: ZScoreConfig = Field(default_factory=ZScoreConfig)
    bkpt_selection: BkptSelectionConfig = Field(default_factory=BkptSelectionConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    retrain: RetrainConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def ensure_sections(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data.setdefault("algo", {})
        data.setdefault("test", {})
        data.setdefault("metrics", {})
        data.setdefault("log", {})
        data.setdefault("robustness", {"enabled": False})
        data.setdefault("stability", {"enabled": False})
        data.setdefault("streaming", {"enabled": False})
        data.setdefault("panel", {"enabled": False})
        data.setdefault("uncertainty", {"enabled": False})
        data.setdefault("export", {})
        data.setdefault("events", {"enabled": False})
        data.setdefault("zscore", {"enabled": False})
        data.setdefault("bkpt_selection", {"enabled": False})
        data.setdefault("forecast", {"enabled": False})
        return data

    def to_params(self) -> dict[str, Any]:
        """Plain dict for pipeline internals (string enums → strings)."""
        return self.model_dump(mode="json", exclude_none=False)


@dataclass
class RunContext:
    """Runtime state injected during a pipeline run (not part of YAML)."""

    test_num: int = 0
    row: int = 0
    image_dir: str | None = None
    results_writer: Any = None
    template: Any = None
    data_params: dict[str, Any] = field(default_factory=dict)
    pipeline_params: dict[str, Any] | None = None

    def into_misc(self, metrics: dict[str, Any]) -> dict[str, Any]:
        """Shape expected by Graph 1's misc_params / case_params merge."""
        return {
            "test_num": self.test_num,
            "row": self.row,
            "results_writer": self.results_writer,
            "image_dir": self.image_dir,
            "template": self.template,
            "metrics": metrics,
            "data_params": self.data_params,
        }


_UNIMPLEMENTED_POST_PROCESSING = frozenset(
    {
        PostProcessing.ENTROPY.value,
        PostProcessing.NEIGHBOR_COMPARISON.value,
        PostProcessing.INTERVAL_OVERLAP.value,
        PostProcessing.INTERVAL_OVERLAP_EFFICIENT.value,
        PostProcessing.LAG_INTERVAL.value,
    }
)


def _reject_unimplemented_post_processing(params: dict[str, Any]) -> None:
    """Refuse post-processing methods that have no algorithm.

    ``entropy``, ``neighbor_comparison``, ``interval_overlap``,
    ``interval_overlap_efficient``, and ``lag_interval`` used to pass
    through unchanged. No spec defines them, so a config that names one fails here.
    """
    methods = (params.get("algo") or {}).get("post_processing_method") or []
    refused = [
        str(method)
        for method in methods
        if str(method) in _UNIMPLEMENTED_POST_PROCESSING
    ]
    if not refused:
        return
    listed = ", ".join(refused)
    raise ValueError(
        "algo.post_processing_method includes unimplemented method(s): "
        f"{listed}. Use majority_voting or nopost_processing."
    )


def coerce_params(config: Config | dict[str, Any]) -> dict[str, Any]:
    """Accept Config or dict; always return a validated params dict.

    Runtime objects under ``retrain.regimes_df`` (e.g. a polars DataFrame)
    are preserved across validation — pydantic ``mode='json'`` cannot dump them.
    Unimplemented ``post_processing_method`` values raise ``ValueError``.
    """
    regimes_df = None
    if isinstance(config, Config):
        if config.retrain is not None and config.retrain.regimes_df is not None:
            regimes_df = config.retrain.regimes_df
            config.retrain.regimes_df = None
        params = config.to_params()
    else:
        raw = dict(config)
        retrain = raw.get("retrain")
        if isinstance(retrain, dict) and "regimes_df" in retrain:
            regimes_df = retrain.pop("regimes_df")
            raw["retrain"] = dict(retrain)
        params = Config.model_validate(raw).to_params()

    if regimes_df is not None:
        params.setdefault("retrain", {})
        if params["retrain"] is None:
            params["retrain"] = {}
        params["retrain"]["regimes_df"] = regimes_df
    _reject_unimplemented_post_processing(params)
    return params


def load_config(
    path: str | Path,
    *,
    img_dir: str,
    log_dir: str,
) -> Config:
    """Read YAML, substitute path placeholders, validate into ``Config``."""
    import yaml

    path = Path(path)
    text = path.read_text(encoding="utf-8")
    text = text.replace("${LOG_DIR}", log_dir).replace("${IMG_DIR}", img_dir)
    raw = yaml.safe_load(text) or {}
    return Config.model_validate(raw)


# Silence unused-import noise for option types documented in field defaults.
_ = (GammaMethod, HyperparamMethod, SearchMethod)
