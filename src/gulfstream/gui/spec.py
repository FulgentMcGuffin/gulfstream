"""Field registry: one :class:`FieldSpec` per settable ``Config`` path.

This is the contract behind "every parameter is reachable from the GUI".
``tests/gui/test_spec_coverage.py`` walks :class:`~gulfstream.common.config.Config`
and fails if any leaf field is missing here, so adding a config field forces a
deliberate decision about how a user sets it.

Specs carry the plain-English label and help text a non-programmer needs; the
:mod:`gulfstream.gui.widgets.factory` turns them into widgets, and pages simply
declare which paths they show in which order.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field

from gulfstream.common.options import (
    BkptSelectionMethod,
    BootstrapScheme,
    ClassicalDetector,
    DetectionBackend,
    DimredMethod,
    FeatureMapApprox,
    ForecastMethod,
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
    SourceType,
    StatTest,
    VolLabeling,
    ZScoreMethod,
)


class FieldKind(StrEnum):
    """How a value is edited."""

    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    TEXT = "text"
    ENUM = "enum"
    COLUMNS = "columns"  # multi-select over the loaded feature columns
    DIR = "dir"  # directory chooser
    FILE = "file"  # file chooser
    KERNEL_PARAMS = "kernel_params"  # list of {kernel, gamma_method, ...}
    HYPERPARAM = "hyperparam"  # test lag/window/sample_size method block
    KEY_VALUE = "key_value"  # free-form mapping
    INT_LIST = "int_list"  # list of ints, not a sweep (e.g. TCN channels)
    STRING_LIST = "string_list"  # list of free strings
    GROUP_LIST = "group_list"  # list of lists of column names (panel groups)


class Tier(StrEnum):
    """Which audience a field is shown to."""

    SIMPLE = "simple"  # always visible; the ~25 knobs that change the answer
    EXPERT = "expert"  # visible in Expert mode


class Page(StrEnum):
    """Which page of the app owns the field."""

    DATA = "data"
    FEATURES = "features"
    DETECTION = "detection"
    REFINEMENT = "refinement"
    PREDICTION = "prediction"
    EXTRAS = "extras"
    RUN = "run"


class FieldSpec(BaseModel):
    """Everything the UI needs to render and explain one setting."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    path: str = Field(
        description="Dotted path into the stage config, e.g. 'algo.depth'."
    )
    label: str
    help: str = ""
    kind: FieldKind = FieldKind.TEXT
    page: Page = Page.EXTRAS
    group: str = Field(default="", description="Card heading within the page.")
    tier: Tier = Tier.EXPERT
    enum: type[StrEnum] | None = None
    sweep: bool = Field(
        default=False,
        description="Value is a list because it is a parameter sweep; the editor "
        "offers a single value by default and chips for multiple.",
    )
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    decimals: int = 3
    suffix: str = ""
    depends_on: str | None = Field(
        default=None,
        description="Path of a controlling field, e.g. 'algo.detection_backend'.",
    )
    depends_value: Any = Field(
        default=None,
        description="Show only when depends_on holds this value (or contains it).",
    )

    @property
    def section(self) -> str:
        """Top-level config section this field belongs to."""
        return self.path.split(".", 1)[0]


def _spec(path: str, label: str, **kw: Any) -> FieldSpec:
    return FieldSpec(path=path, label=label, **kw)


# --------------------------------------------------------------------- algo

_ALGO: list[FieldSpec] = [
    _spec(
        "algo.detection_backend",
        "Detection approach",
        kind=FieldKind.ENUM,
        enum=DetectionBackend,
        sweep=True,
        page=Page.DETECTION,
        group="Approach",
        tier=Tier.SIMPLE,
        help="Kernel/ruptures searches for change points and statistically tests each one. "
        "Classical fits a labelling model (k-means, HMM, GARCH...) and reads regimes off the labels.",
    ),
    _spec(
        "algo.regime_detection_algorithm",
        "Classical model",
        kind=FieldKind.ENUM,
        enum=ClassicalDetector,
        sweep=True,
        page=Page.DETECTION,
        group="Approach",
        tier=Tier.SIMPLE,
        depends_on="algo.detection_backend",
        depends_value="classical",
        help="Which labelling model to fit. Required when the approach is Classical.",
    ),
    _spec(
        "algo.search_method",
        "Change-point search",
        kind=FieldKind.ENUM,
        enum=SearchMethod,
        sweep=True,
        page=Page.DETECTION,
        group="Approach",
        tier=Tier.SIMPLE,
        depends_on="algo.detection_backend",
        depends_value="kernel_ruptures",
        help="Dynamic programming (dynp) is the default single-split search. "
        "PELT is the penalty search. WBS and BOCPD suit noisier series; "
        "MOSUM and KCP scan with a moving window.",
    ),
    _spec(
        "algo.dimred",
        "Signal extraction",
        kind=FieldKind.ENUM,
        enum=DimredMethod,
        sweep=True,
        page=Page.DETECTION,
        group="Signal extraction",
        tier=Tier.SIMPLE,
        help="How many columns are compressed into the few signals regimes are detected on. "
        "PCA is the fast, well-understood default.",
    ),
    _spec(
        "algo.rank_selection_method",
        "How many signals to keep",
        kind=FieldKind.ENUM,
        enum=RankSelection,
        sweep=True,
        page=Page.DETECTION,
        group="Signal extraction",
        tier=Tier.SIMPLE,
        help="Explained variance keeps enough signals to reach the threshold below. "
        "Choose 'user specified' to fix the count yourself.",
    ),
    _spec(
        "algo.threshold",
        "Variance to retain",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Signal extraction",
        tier=Tier.SIMPLE,
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        help="0.9 keeps signals explaining 90% of the movement in your data.",
    ),
    _spec(
        "algo.rank",
        "Number of signals",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Signal extraction",
        minimum=1,
        help="Exact signal count; used when 'how many signals' is 'user specified'.",
    ),
    _spec(
        "algo.regimes",
        "Number of regimes",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Approach",
        tier=Tier.SIMPLE,
        minimum=1,
        help=(
            "How many regimes to find. Classical models and model-based "
            "dimensionality reduction use this as the state count."
        ),
    ),
    _spec(
        "algo.max_breaks",
        "Maximum breakpoints",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Approach",
        minimum=0,
        help=(
            "Upper bound on breakpoints the kernel search may accept. "
            "It keeps the strongest splits and stops at this count. "
            "Leave empty for no cap. Classical detectors ignore this."
        ),
    ),
    _spec(
        "algo.recursive_method",
        "Case handling",
        kind=FieldKind.ENUM,
        enum=RecursiveMethod,
        sweep=True,
        page=Page.DETECTION,
        group="Search depth",
        help="'full' searches the whole signal set at once; 'iterative_pca' peels off components.",
    ),
    _spec(
        "algo.depth",
        "Search depth",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Search depth",
        tier=Tier.SIMPLE,
        minimum=1,
        maximum=10,
        help="How many rounds of splitting to attempt. Deeper finds more, smaller regimes.",
    ),
    _spec(
        "algo.min_regime_length",
        "Shortest regime (rows)",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Search depth",
        tier=Tier.SIMPLE,
        minimum=1,
        help="Regimes shorter than this are not reported. Raise it to suppress noise.",
    ),
    _spec(
        "algo.include_last_regime",
        "Include the final regime",
        kind=FieldKind.BOOL,
        sweep=True,
        page=Page.DETECTION,
        group="Search depth",
        help=(
            "Off by default. A final regime shorter than the minimum length drops the "
            "last change point. Turn it on to keep that change point when the only "
            "short piece is the open tail."
        ),
    ),
    _spec(
        "algo.post_processing_method",
        "Combining repeated runs",
        kind=FieldKind.ENUM,
        enum=PostProcessing,
        sweep=True,
        page=Page.DETECTION,
        group="Search depth",
        help=(
            "How change points found across repeated kernel mappings are reconciled. "
            "majority_voting and nopost_processing run. entropy, neighbor_comparison, "
            "interval_overlap, interval_overlap_efficient, and lag_interval are refused: "
            "they have no implementation."
        ),
    ),
    _spec(
        "algo.entropy_window",
        "Entropy window",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Search depth",
        minimum=1,
        help="Window used by entropy-based rank selection and post-processing.",
    ),
    _spec(
        "algo.feature_map_approx_method",
        "Kernel approximation",
        kind=FieldKind.ENUM,
        enum=FeatureMapApprox,
        sweep=True,
        page=Page.DETECTION,
        group="Kernel",
        depends_on="algo.detection_backend",
        depends_value="kernel_ruptures",
        help="Random Fourier features (RFF) is the standard fast approximation.",
    ),
    _spec(
        "algo.feature_map_kernel_params",
        "Feature-map kernel",
        kind=FieldKind.KERNEL_PARAMS,
        page=Page.DETECTION,
        group="Kernel",
        depends_on="algo.detection_backend",
        depends_value="kernel_ruptures",
        help="Kernel and bandwidth used to build the random feature map.",
    ),
    _spec(
        "algo.ruptures_kernel_params",
        "Search kernel",
        kind=FieldKind.KERNEL_PARAMS,
        page=Page.DETECTION,
        group="Kernel",
        depends_on="algo.detection_backend",
        depends_value="kernel_ruptures",
        help="Kernel and bandwidth the change-point search itself uses.",
    ),
    _spec(
        "algo.kpca_kernel_params",
        "Kernel-PCA kernel",
        kind=FieldKind.KERNEL_PARAMS,
        page=Page.DETECTION,
        group="Kernel",
        depends_on="algo.dimred",
        depends_value="kpca",
        help="Kernel used when signal extraction is Kernel PCA.",
    ),
    _spec(
        "algo.num_features",
        "Random features",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Kernel",
        minimum=1,
        depends_on="algo.detection_backend",
        depends_value="kernel_ruptures",
        help="Size of the random feature map. Higher is more accurate and slower.",
    ),
    _spec(
        "algo.num_mappings",
        "Repeat mappings",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Kernel",
        minimum=1,
        depends_on="algo.detection_backend",
        depends_value="kernel_ruptures",
        help="How many random mappings to draw. The search concatenates them "
        "column-wise so the cost averages the maps. The statistical test "
        "uses the first mapping.",
    ),
    _spec(
        "algo.random_state",
        "Random seed",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Search depth",
        help="Fixes randomness so a run repeats exactly, including RFF and "
        "Nyström maps (later mappings add a fixed offset) and Gaussian HMM "
        "restarts (start i uses this seed plus i). Defaults to 42; an empty "
        "list leaves the run unseeded. Set automatically when 'Reproducible "
        "run' is on.",
    ),
    _spec(
        "algo.hmm_n_init",
        "HMM random restarts",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=1,
        help="How many Gaussian HMMs to fit. The highest score() is kept. "
        "1 (the default when this is empty) is a single fit. Start i uses "
        "random_state + i. An omitted seed with one restart stays unseeded.",
    ),
    _spec(
        "algo.hdp_fix_transitions",
        "Fix sticky transitions",
        kind=FieldKind.BOOL,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        depends_on="algo.regime_detection_algorithm",
        depends_value="sticky_hdp_hmm",
        help="Hold the sticky HDP-HMM transition matrix at the prior drawn "
        "for this fit. Off (the default) lets EM update it.",
    ),
    _spec(
        "algo.ms_var_method",
        "MS-VAR likelihood",
        kind=FieldKind.ENUM,
        enum=MsVarMethod,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        depends_on="algo.regime_detection_algorithm",
        depends_value="ms_var",
        help="hamilton (the default) fits a Markov-switching VAR(1) on the "
        "principal components: each state has its own intercept, lag matrix, "
        "and covariance, estimated by EM with a Hamilton filter and a Kim "
        "smoother. stacked_hmm keeps the diagonal Gaussian HMM on stacked lags.",
    ),
    _spec(
        "algo.ms_var_export_model",
        "Export MS-VAR fit",
        kind=FieldKind.BOOL,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        depends_on="algo.regime_detection_algorithm",
        depends_value="ms_var",
        help="Attach the fitted Markov-switching VAR (transition matrix, last "
        "state probabilities, per-state parameters) to the result as "
        "regime_model. Off (the default) returns no model.",
    ),
    _spec(
        "algo.vol_labeling",
        "Volatility labelling",
        kind=FieldKind.ENUM,
        enum=VolLabeling,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        depends_on="algo.regime_detection_algorithm",
        depends_value=["garch", "stochastic_vol"],
        help="quantile (the default) cuts log volatility at equal-count "
        "thresholds. hmm fits a K-state Gaussian HMM on log volatility and "
        "uses its Viterbi path, so a short high-vol spell can stay its own "
        "regime. Applies to GARCH and stochastic volatility.",
    ),
    # --- method-specific signal-extraction parameters -----------------------
    _spec(
        "algo.dmd_stride",
        "DMD stride",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=1,
        depends_on="algo.dimred",
        depends_value="dmd",
        help="Row step between DMD snapshots.",
    ),
    _spec(
        "algo.dmd_rolling_window",
        "DMD window",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=2,
        depends_on="algo.dimred",
        depends_value="dmd",
        help="Rolling window length for DMD modes.",
    ),
    _spec(
        "algo.tsne_perplexity",
        "t-SNE perplexity",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=1.0,
        depends_on="algo.dimred",
        depends_value="tsne",
        help="Effective neighbour count; 5-50 is typical.",
    ),
    _spec(
        "algo.tsne_n_iter",
        "t-SNE iterations",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=250,
        depends_on="algo.dimred",
        depends_value="tsne",
    ),
    _spec(
        "algo.umap_num_neighbors",
        "UMAP neighbours",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=2.0,
        depends_on="algo.dimred",
        depends_value="umap",
        help="Low values preserve local structure, high values global structure.",
    ),
    _spec(
        "algo.umap_min_dist",
        "UMAP minimum distance",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        depends_on="algo.dimred",
        depends_value="umap",
    ),
    _spec(
        "algo.umap_metric",
        "UMAP metric",
        kind=FieldKind.TEXT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        depends_on="algo.dimred",
        depends_value="umap",
        help="Distance metric, e.g. euclidean, cosine, correlation.",
    ),
    _spec(
        "algo.ica_max_iter",
        "ICA iterations",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=1,
        depends_on="algo.dimred",
        depends_value="ica",
    ),
    _spec(
        "algo.ns_lambda",
        "Nelson-Siegel lambda",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        depends_on="algo.dimred",
        depends_value="nelson_siegel",
        help=(
            "Decay per year (default 0.7308). Maturities are parsed in years. "
            "0.0609 is the per-month Diebold–Li value."
        ),
    ),
    _spec(
        "algo.ns_maturities",
        "Nelson-Siegel maturities",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        depends_on="algo.dimred",
        depends_value="nelson_siegel",
        help="Maturities in years, matching your curve columns in order.",
    ),
    _spec(
        "algo.factor_order",
        "Factor order",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=1,
        depends_on="algo.dimred",
        depends_value="dynamic_factor",
        help="Number of latent factors in the dynamic factor model.",
    ),
    _spec(
        "algo.df_maxiter",
        "Factor model iterations",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=1,
        depends_on="algo.dimred",
        depends_value="dynamic_factor",
    ),
    _spec(
        "algo.fpca_smooth_window",
        "Functional PCA smoothing",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Method options",
        minimum=1,
        depends_on="algo.dimred",
        depends_value="fpca",
    ),
    # --- search-method-specific parameters -----------------------------------
    _spec(
        "algo.wbs_n_intervals",
        "WBS random intervals",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Search options",
        minimum=1,
        depends_on="algo.search_method",
        depends_value="wbs",
        help="More intervals find more candidates at higher cost.",
    ),
    _spec(
        "algo.wbs_threshold",
        "WBS threshold",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Search options",
        depends_on="algo.search_method",
        depends_value="wbs",
        help="Leave empty to search for a threshold automatically.",
    ),
    _spec(
        "algo.bocpd_hazard",
        "Change probability per row",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Search options",
        minimum=0.0,
        maximum=1.0,
        decimals=5,
        depends_on="algo.search_method",
        depends_value="bocpd",
        help="Prior chance any given row starts a new regime. 1/250 ~ one change a year on daily data.",
    ),
    _spec(
        "algo.bocpd_threshold",
        "BOCPD threshold",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Search options",
        minimum=0.0,
        maximum=1.0,
        depends_on="algo.search_method",
        depends_value="bocpd",
        help="Posterior probability at which a change is accepted.",
    ),
    _spec(
        "algo.bocpd_max_run",
        "BOCPD maximum run length",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Search options",
        minimum=1,
        depends_on="algo.search_method",
        depends_value="bocpd",
        help="Caps memory use on long series. Empty means unlimited.",
    ),
    _spec(
        "algo.mosum_bandwidth",
        "MOSUM bandwidth",
        kind=FieldKind.INT,
        sweep=True,
        page=Page.DETECTION,
        group="Search options",
        minimum=2,
        depends_on="algo.search_method",
        depends_value="mosum",
        help="Half-width of the moving window, in rows.",
    ),
    _spec(
        "algo.mosum_threshold",
        "MOSUM threshold",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Search options",
        depends_on="algo.search_method",
        depends_value="mosum",
        help="Leave empty for an automatic threshold.",
    ),
]

# --------------------------------------------------------------------- test

_TEST: list[FieldSpec] = [
    _spec(
        "test.choice",
        "Confirmation test",
        kind=FieldKind.ENUM,
        enum=StatTest,
        sweep=True,
        page=Page.DETECTION,
        group="Confirming a change",
        tier=Tier.SIMPLE,
        help="Each candidate change point must pass this test before it is reported. "
        "MMD compares whole distributions; energy distance and Hotelling are cheaper alternatives.",
    ),
    _spec(
        "test.significance_level",
        "Significance level",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.DETECTION,
        group="Confirming a change",
        tier=Tier.SIMPLE,
        minimum=0.0,
        maximum=1.0,
        step=0.01,
        help="How much evidence is required. 0.05 is standard; lower reports fewer, "
        "more certain changes.",
    ),
    _spec(
        "test.lag",
        "Autocorrelation lag",
        kind=FieldKind.HYPERPARAM,
        page=Page.DETECTION,
        group="Confirming a change",
        help="Rows to skip so samples either side of a change are not autocorrelated.",
    ),
    _spec(
        "test.window",
        "Comparison window",
        kind=FieldKind.HYPERPARAM,
        page=Page.DETECTION,
        group="Confirming a change",
        help="How many rows either side of a candidate change are compared.",
    ),
    _spec(
        "test.sample_size",
        "Sample size",
        kind=FieldKind.HYPERPARAM,
        page=Page.DETECTION,
        group="Confirming a change",
        help="How many observations are drawn from each side for the test.",
    ),
    _spec(
        "test.permutation.scheme",
        "Permutation scheme",
        kind=FieldKind.ENUM,
        enum=PermutationScheme,
        page=Page.DETECTION,
        group="Confirming a change",
        help="How the 'no change' reference is built. Independent rows (iid) is the "
        "default. Block keeps neighbouring rows together, which is fairer when "
        "the series is autocorrelated.",
    ),
    _spec(
        "test.n_permutations",
        "Permutation count",
        kind=FieldKind.INT,
        page=Page.DETECTION,
        group="Confirming a change",
        minimum=1,
        help="How many reshuffles build the 'no change' reference. Leave empty to use "
        "50 (100 for the permutation MMD test), raised automatically when a "
        "stricter significance level would otherwise be unreachable. With "
        "Benjamini–Hochberg, the empty count is also raised so the smallest "
        "adjusted threshold can still be reached.",
    ),
    _spec(
        "test.multiple_testing",
        "Multiple testing",
        kind=FieldKind.ENUM,
        enum=MultipleTesting,
        page=Page.DETECTION,
        group="Confirming a change",
        help="How p-values are judged across candidate changes. None keeps each "
        "test's own decision. Benjamini–Hochberg drops candidates that do not "
        "survive a false-discovery correction, and records them as rejected.",
    ),
    _spec(
        "test.selection_null",
        "Selection null",
        kind=FieldKind.ENUM,
        enum=SelectionNull,
        page=Page.DETECTION,
        group="Confirming a change",
        help="What the reshuffles compare against. None tests the split the "
        "search chose against a fixed split, which favours finding a change. "
        "Search reshuffles the whole segment and re-runs the one-break search "
        "on each reshuffle, so the reference includes the search's own "
        "best-split advantage. Slower, fewer false breaks.",
    ),
    _spec(
        "test.permutation.block_length",
        "Block length",
        kind=FieldKind.TEXT,
        page=Page.DETECTION,
        group="Confirming a change",
        depends_on="test.permutation.scheme",
        depends_value="block",
        help="Length of each block when the scheme is block. Type auto to set it from "
        "a 95% upper bound on the average lag-1 autocorrelation of the two windows, "
        "each after its own mean is removed. When that bound is at least 0.8 the "
        "length is at least 16. Or type a positive integer. A length that leaves "
        "fewer than 8 blocks logs a warning to raise the test window.",
    ),
    _spec(
        "test.permutation.on_few_blocks",
        "When blocks are few",
        kind=FieldKind.ENUM,
        enum=OnFewBlocks,
        page=Page.DETECTION,
        group="Confirming a change",
        depends_on="test.permutation.scheme",
        depends_value="block",
        help="What to do when the block length leaves fewer than 8 blocks or the "
        "automatic length is clipped. Warn only logs. Widen enlarges both test "
        "windows within the segment until 8 blocks fit or the segment edge is hit.",
    ),
]

# ------------------------------------------------------------------ metrics

_METRICS: list[FieldSpec] = [
    _spec(
        "metrics.mode",
        "Output mode",
        kind=FieldKind.ENUM,
        enum=MetricsMode,
        page=Page.EXTRAS,
        group="Reporting",
        tier=Tier.SIMPLE,
        help="Whether charts and reports are written to disk, shown, or both.",
    ),
    _spec(
        "metrics.dir",
        "Report folder",
        kind=FieldKind.DIR,
        page=Page.EXTRAS,
        group="Reporting",
        help="Set automatically to the run folder. Override only if you need a fixed location.",
    ),
    _spec(
        "metrics.image_dir",
        "Chart folder",
        kind=FieldKind.DIR,
        page=Page.EXTRAS,
        group="Reporting",
        help="Set automatically per run; leave empty.",
    ),
    _spec(
        "metrics.plot",
        "Produce charts",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Reporting",
        tier=Tier.SIMPLE,
        help="Turn off for a much faster run when you only want the breakpoint list.",
    ),
    _spec(
        "metrics.plot_ci_ribbons",
        "Shade uncertainty bands",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Reporting",
        help="Draw the confidence band around each change point on regime charts.",
    ),
    _spec(
        "metrics.features_to_plot",
        "Columns to chart",
        kind=FieldKind.COLUMNS,
        page=Page.FEATURES,
        group="Charting",
        tier=Tier.SIMPLE,
        help="Which of your columns appear on the regime chart. Empty picks the first few.",
    ),
    _spec(
        "metrics.explainability_features",
        "Columns to explain",
        kind=FieldKind.COLUMNS,
        page=Page.FEATURES,
        group="Explainability",
        tier=Tier.SIMPLE,
        help="Columns used to explain what distinguishes each regime. Empty picks the first few.",
    ),
    _spec(
        "metrics.requested_features_for_distances",
        "Columns for distance analysis",
        kind=FieldKind.COLUMNS,
        page=Page.FEATURES,
        group="Explainability",
        help="Force specific columns into the between-regime distance report.",
    ),
    _spec(
        "metrics.num_top_features_for_distances",
        "Top columns by distance",
        kind=FieldKind.INT,
        page=Page.FEATURES,
        group="Explainability",
        minimum=1,
        help="How many of the most-changed columns to include automatically.",
    ),
    _spec(
        "metrics.num_samples",
        "Samples per regime",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Reporting",
        minimum=1,
        help="Observations drawn per regime when building summary statistics.",
    ),
    _spec(
        "metrics.num_features",
        "Columns per chart",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Reporting",
        minimum=1,
    ),
    _spec(
        "metrics.num_components",
        "Components to display",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Reporting",
        minimum=1,
        help="How many extracted signals to show in diagnostic charts.",
    ),
    _spec(
        "metrics.num_shap",
        "SHAP columns",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Reporting",
        minimum=1,
        help="How many columns appear in the SHAP importance chart.",
    ),
    _spec(
        "metrics.warn_threshold",
        "Warning threshold",
        kind=FieldKind.FLOAT,
        page=Page.EXTRAS,
        group="Reporting",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        help="Score below which a regime is flagged as poorly separated.",
    ),
    _spec(
        "metrics.exp_tree_accuracy",
        "Explanation tree accuracy",
        kind=FieldKind.FLOAT,
        sweep=True,
        page=Page.EXTRAS,
        group="Reporting",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        help="Target accuracy for the decision tree that describes each regime in plain rules.",
    ),
    _spec(
        "metrics.exp_tree_bps_decimals",
        "Show rules in basis points",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Reporting",
        help="Format explanation-tree thresholds as basis points instead of decimals.",
    ),
    _spec(
        "metrics.regime_cluster_algorithms",
        "Regime grouping method",
        kind=FieldKind.ENUM,
        enum=RegimeClusterAlgorithm,
        sweep=True,
        page=Page.EXTRAS,
        group="Reporting",
        help="How similar regimes are grouped together in the summary report.",
    ),
    _spec(
        "metrics.developer_mode",
        "Developer diagnostics",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Reporting",
        help="Emit extra internal diagnostics. Off for normal use.",
    ),
]

# ---------------------------------------------------------------------- log

_LOG: list[FieldSpec] = [
    _spec(
        "log.dir",
        "Log folder",
        kind=FieldKind.DIR,
        page=Page.EXTRAS,
        group="Logging",
        help="Set automatically to the run folder.",
    ),
    _spec(
        "log.level",
        "Log detail",
        kind=FieldKind.TEXT,
        page=Page.EXTRAS,
        group="Logging",
        help="DEBUG, INFO, WARNING or ERROR. INFO is the useful default.",
    ),
]

# ------------------------------------------------------------ optional stages

_STAGES: list[FieldSpec] = [
    # Robustness
    _spec(
        "robustness.enabled",
        "Check robustness",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Robustness",
        tier=Tier.SIMPLE,
        help="Re-run detection under varied settings and report which change points survive.",
    ),
    _spec(
        "robustness.perturbations",
        "Settings to vary",
        kind=FieldKind.KEY_VALUE,
        page=Page.EXTRAS,
        group="Robustness",
        depends_on="robustness.enabled",
        depends_value=True,
        help="Setting name to list of alternative values, e.g. depth: [1, 2, 3].",
    ),
    _spec(
        "robustness.match_tolerance",
        "Match tolerance (rows)",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Robustness",
        minimum=0,
        depends_on="robustness.enabled",
        depends_value=True,
        help="How far apart two change points can be and still count as the same one.",
    ),
    _spec(
        "robustness.low_persistence_threshold",
        "Low-persistence threshold",
        kind=FieldKind.FLOAT,
        page=Page.EXTRAS,
        group="Robustness",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        depends_on="robustness.enabled",
        depends_value=True,
        help="Change points surviving fewer than this fraction of variations are flagged.",
    ),
    # Stability
    _spec(
        "stability.enabled",
        "Check stability",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Stability",
        tier=Tier.SIMPLE,
        help="Re-run on subsets of your data and columns to see whether regimes hold up.",
    ),
    _spec(
        "stability.leave_one_source_out",
        "Drop one source at a time",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Stability",
        depends_on="stability.enabled",
        depends_value=True,
    ),
    _spec(
        "stability.leave_one_tenor_out",
        "Drop one tenor at a time",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Stability",
        depends_on="stability.enabled",
        depends_value=True,
    ),
    _spec(
        "stability.time_windows",
        "Time-window settings",
        kind=FieldKind.KEY_VALUE,
        page=Page.EXTRAS,
        group="Stability",
        depends_on="stability.enabled",
        depends_value=True,
        help="e.g. mode: expanding, min_frac: 0.5",
    ),
    _spec(
        "stability.match_tolerance",
        "Match tolerance (rows)",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Stability",
        minimum=0,
        depends_on="stability.enabled",
        depends_value=True,
    ),
    _spec(
        "stability.stability_floor",
        "Stability floor",
        kind=FieldKind.FLOAT,
        page=Page.EXTRAS,
        group="Stability",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        depends_on="stability.enabled",
        depends_value=True,
        help="Minimum agreement across subsets before a regime set is called stable.",
    ),
    # Streaming
    _spec(
        "streaming.enabled",
        "Run as a growing history",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Streaming",
        tier=Tier.SIMPLE,
        help="Detect regimes as the data arrived, step by step, rather than all at once. "
        "Shows what you would have known at each point in time.",
    ),
    _spec(
        "streaming.mode",
        "Window style",
        kind=FieldKind.TEXT,
        page=Page.EXTRAS,
        group="Streaming",
        depends_on="streaming.enabled",
        depends_value=True,
        help="'expanding' uses all history each step; 'rolling' uses a fixed window.",
    ),
    _spec(
        "streaming.step",
        "Rows per step",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Streaming",
        minimum=1,
        depends_on="streaming.enabled",
        depends_value=True,
    ),
    _spec(
        "streaming.min_history",
        "Minimum history",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Streaming",
        minimum=1,
        depends_on="streaming.enabled",
        depends_value=True,
        help="Rows required before the first detection runs.",
    ),
    _spec(
        "streaming.window",
        "Rolling window",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Streaming",
        minimum=1,
        depends_on="streaming.enabled",
        depends_value=True,
        help="Window length when the style is 'rolling'.",
    ),
    _spec(
        "streaming.lock_prefix",
        "Freeze confirmed history",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Streaming",
        depends_on="streaming.enabled",
        depends_value=True,
        help="Once a change point is confirmed, later steps cannot move it.",
    ),
    _spec(
        "streaming.match_tolerance",
        "Match tolerance (rows)",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Streaming",
        minimum=0,
        depends_on="streaming.enabled",
        depends_value=True,
    ),
    # Panel
    _spec(
        "panel.enabled",
        "Detect jointly across groups",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Panel",
        tier=Tier.SIMPLE,
        help="Find one shared set of change points across several groups of columns "
        "(countries, desks, books) instead of separate ones.",
    ),
    _spec(
        "panel.groupby",
        "Group by",
        kind=FieldKind.TEXT,
        page=Page.EXTRAS,
        group="Panel",
        depends_on="panel.enabled",
        depends_value=True,
        help="'source', 'tenor', or 'columns' to use the explicit groups below.",
    ),
    _spec(
        "panel.combine",
        "Combine rule",
        kind=FieldKind.TEXT,
        page=Page.EXTRAS,
        group="Panel",
        depends_on="panel.enabled",
        depends_value=True,
        help="'majority', 'intersection' (strictest), or 'union' (most inclusive).",
    ),
    _spec(
        "panel.min_group_frac",
        "Minimum group agreement",
        kind=FieldKind.FLOAT,
        page=Page.EXTRAS,
        group="Panel",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        depends_on="panel.enabled",
        depends_value=True,
        help="Fraction of groups that must agree for a shared change point.",
    ),
    _spec(
        "panel.match_tolerance",
        "Match tolerance (rows)",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Panel",
        minimum=0,
        depends_on="panel.enabled",
        depends_value=True,
    ),
    _spec(
        "panel.groups",
        "Explicit groups",
        kind=FieldKind.GROUP_LIST,
        page=Page.EXTRAS,
        group="Panel",
        depends_on="panel.enabled",
        depends_value=True,
        help="One group of column names per line, comma separated.",
    ),
    # Uncertainty
    _spec(
        "uncertainty.enabled",
        "Estimate uncertainty bands",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Uncertainty",
        tier=Tier.SIMPLE,
        help="Report a date range around each change point rather than a single date.",
    ),
    _spec(
        "uncertainty.sources",
        "Evidence sources",
        kind=FieldKind.STRING_LIST,
        page=Page.EXTRAS,
        group="Uncertainty",
        depends_on="uncertainty.enabled",
        depends_value=True,
        help="'robustness', 'bootstrap', and/or 'profile'. "
        "The default is robustness and profile. "
        "'profile' is a Hansen likelihood-ratio band on the mapped search frame "
        "and can leave out the baseline break.",
    ),
    _spec(
        "uncertainty.level",
        "Confidence level",
        kind=FieldKind.FLOAT,
        page=Page.EXTRAS,
        group="Uncertainty",
        minimum=0.5,
        maximum=0.999,
        step=0.05,
        depends_on="uncertainty.enabled",
        depends_value=True,
    ),
    _spec(
        "uncertainty.match_tolerance",
        "Match tolerance (rows)",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Uncertainty",
        minimum=0,
        depends_on="uncertainty.enabled",
        depends_value=True,
    ),
    _spec(
        "uncertainty.n_bootstrap",
        "Bootstrap resamples",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Uncertainty",
        minimum=1,
        depends_on="uncertainty.enabled",
        depends_value=True,
        help="More resamples give tighter bands and take longer.",
    ),
    _spec(
        "uncertainty.bootstrap_block",
        "Bootstrap block length",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Uncertainty",
        minimum=1,
        depends_on="uncertainty.enabled",
        depends_value=True,
        help="Block size that preserves short-term correlation when resampling.",
    ),
    _spec(
        "uncertainty.bootstrap_scheme",
        "Bootstrap scheme",
        kind=FieldKind.ENUM,
        enum=BootstrapScheme,
        page=Page.EXTRAS,
        group="Uncertainty",
        depends_on="uncertainty.enabled",
        depends_value=True,
        help="Within regime resamples inside each detected regime and keeps those "
        "regimes in order, so every replicate contains the baseline break by "
        "construction. Circular resamples the whole series and can wrap "
        "across the ends.",
    ),
    _spec(
        "uncertainty.profile_variance",
        "Profile band variance",
        kind=FieldKind.ENUM,
        enum=ProfileVariance,
        page=Page.EXTRAS,
        group="Uncertainty",
        depends_on="uncertainty.enabled",
        depends_value=True,
        help="Long run scales the profile band's noise variance by "
        "(1 + rho) / (1 - rho) from the residual lag-1 autocorrelation, "
        "widening bands under autocorrelated noise. IID uses the plain "
        "residual variance.",
    ),
    # Export / events
    _spec(
        "export.excel.enabled",
        "Export Excel workbook",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Export",
        tier=Tier.SIMPLE,
        help="Write change points, confidence bands, and group support to .xlsx.",
    ),
    _spec(
        "export.excel.path",
        "Workbook path",
        kind=FieldKind.FILE,
        page=Page.EXTRAS,
        group="Export",
        depends_on="export.excel.enabled",
        depends_value=True,
        help="Leave empty to write into the run's report folder.",
    ),
    _spec(
        "export.excel.dir",
        "Workbook folder",
        kind=FieldKind.DIR,
        page=Page.EXTRAS,
        group="Export",
        depends_on="export.excel.enabled",
        depends_value=True,
    ),
    _spec(
        "export.excel.filename",
        "Workbook filename",
        kind=FieldKind.TEXT,
        page=Page.EXTRAS,
        group="Export",
        depends_on="export.excel.enabled",
        depends_value=True,
    ),
    _spec(
        "events.enabled",
        "Write an event feed",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Export",
        help="Append one JSON line per detected change, for dashboards or downstream systems.",
    ),
    _spec(
        "events.path",
        "Event file path",
        kind=FieldKind.FILE,
        page=Page.EXTRAS,
        group="Export",
        depends_on="events.enabled",
        depends_value=True,
    ),
    _spec(
        "events.dir",
        "Event folder",
        kind=FieldKind.DIR,
        page=Page.EXTRAS,
        group="Export",
        depends_on="events.enabled",
        depends_value=True,
    ),
    _spec(
        "events.filename",
        "Event filename",
        kind=FieldKind.TEXT,
        page=Page.EXTRAS,
        group="Export",
        depends_on="events.enabled",
        depends_value=True,
    ),
    _spec(
        "events.append",
        "Append to existing feed",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Export",
        depends_on="events.enabled",
        depends_value=True,
        help="Off overwrites the file on every run.",
    ),
    # Z-scores
    _spec(
        "zscore.enabled",
        "Regime-aware z-scores",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Z-scores",
        tier=Tier.SIMPLE,
        help="Score how unusual each observation is relative to its own regime, "
        "accounting for how columns move together.",
    ),
    _spec(
        "zscore.method",
        "Z-score basis",
        kind=FieldKind.ENUM,
        enum=ZScoreMethod,
        page=Page.EXTRAS,
        group="Z-scores",
        depends_on="zscore.enabled",
        depends_value=True,
        help="'pooled' shares one covariance across regimes; 'covariance_aware' uses each "
        "regime's own covariance; 'mixture' adds the between-regime spread of the means "
        "to the weighted within-regime covariances.",
    ),
    _spec(
        "zscore.reg",
        "Covariance regularisation",
        kind=FieldKind.FLOAT,
        page=Page.EXTRAS,
        group="Z-scores",
        minimum=0.0,
        decimals=10,
        depends_on="zscore.enabled",
        depends_value=True,
        help="Small value added to stabilise the covariance inverse.",
    ),
    # Breakpoint-count learning
    _spec(
        "bkpt_selection.enabled",
        "Learn the number of regimes",
        kind=FieldKind.BOOL,
        page=Page.EXTRAS,
        group="Regime count",
        tier=Tier.SIMPLE,
        help="Choose the regime count from the data instead of fixing it. "
        "Note: currently applies to the Classical approach only.",
    ),
    _spec(
        "bkpt_selection.method",
        "Selection method",
        kind=FieldKind.ENUM,
        enum=BkptSelectionMethod,
        page=Page.EXTRAS,
        group="Regime count",
        depends_on="bkpt_selection.enabled",
        depends_value=True,
        help="'elbow' finds where extra regimes stop helping; 'lasso' penalises complexity.",
    ),
    _spec(
        "bkpt_selection.k_max",
        "Maximum regimes to consider",
        kind=FieldKind.INT,
        page=Page.EXTRAS,
        group="Regime count",
        minimum=1,
        depends_on="bkpt_selection.enabled",
        depends_value=True,
    ),
    _spec(
        "bkpt_selection.nu",
        "Complexity penalty",
        kind=FieldKind.FLOAT,
        page=Page.EXTRAS,
        group="Regime count",
        minimum=0.0,
        step=0.01,
        depends_on="bkpt_selection.enabled",
        depends_value=True,
        help="Higher values prefer fewer regimes.",
    ),
]

# ----------------------------------------------------------------- forecast

_FORECAST: list[FieldSpec] = [
    _spec(
        "forecast.enabled",
        "Forecast ahead",
        kind=FieldKind.BOOL,
        page=Page.PREDICTION,
        group="Forecast",
        tier=Tier.SIMPLE,
        help="Fit a model on the full history and project the chosen column forward.",
    ),
    _spec(
        "forecast.method",
        "Forecast model",
        kind=FieldKind.ENUM,
        enum=ForecastMethod,
        page=Page.PREDICTION,
        group="Forecast",
        tier=Tier.SIMPLE,
        depends_on="forecast.enabled",
        depends_value=True,
        help="Gradient boosting (XGBoost) is fast and robust. TCN is a neural network "
        "that can capture longer patterns but needs more data and time.",
    ),
    _spec(
        "forecast.target",
        "Column to forecast",
        kind=FieldKind.COLUMNS,
        page=Page.PREDICTION,
        group="Forecast",
        tier=Tier.SIMPLE,
        depends_on="forecast.enabled",
        depends_value=True,
        help="Leave empty to use the first column.",
    ),
    _spec(
        "forecast.future_steps",
        "Steps ahead",
        kind=FieldKind.INT,
        page=Page.PREDICTION,
        group="Forecast",
        tier=Tier.SIMPLE,
        minimum=1,
        depends_on="forecast.enabled",
        depends_value=True,
        help="How many periods beyond the end of your data to project.",
    ),
    _spec(
        "forecast.xgboost.n_lags",
        "History window (rows)",
        kind=FieldKind.INT,
        page=Page.PREDICTION,
        group="Gradient boosting",
        minimum=1,
        depends_on="forecast.method",
        depends_value="xgboost",
        help="How many past rows the model sees when predicting the next one.",
    ),
    _spec(
        "forecast.xgboost.train_split",
        "Training share",
        kind=FieldKind.FLOAT,
        page=Page.PREDICTION,
        group="Gradient boosting",
        minimum=0.1,
        maximum=0.99,
        step=0.05,
        depends_on="forecast.method",
        depends_value="xgboost",
        help="Fraction of history used for fitting; the rest measures accuracy.",
    ),
    _spec(
        "forecast.xgboost.n_estimators",
        "Number of trees",
        kind=FieldKind.INT,
        page=Page.PREDICTION,
        group="Gradient boosting",
        minimum=1,
        depends_on="forecast.method",
        depends_value="xgboost",
    ),
    _spec(
        "forecast.tcn.seq_length",
        "Sequence length",
        kind=FieldKind.INT,
        page=Page.PREDICTION,
        group="Neural network",
        minimum=1,
        depends_on="forecast.method",
        depends_value="tcn",
    ),
    _spec(
        "forecast.tcn.num_channels",
        "Channels per layer",
        kind=FieldKind.INT_LIST,
        page=Page.PREDICTION,
        group="Neural network",
        depends_on="forecast.method",
        depends_value="tcn",
        help="One number per layer; more layers see further back.",
    ),
    _spec(
        "forecast.tcn.kernel_size",
        "Kernel size",
        kind=FieldKind.INT,
        page=Page.PREDICTION,
        group="Neural network",
        minimum=1,
        depends_on="forecast.method",
        depends_value="tcn",
    ),
    _spec(
        "forecast.tcn.dropout",
        "Dropout",
        kind=FieldKind.FLOAT,
        page=Page.PREDICTION,
        group="Neural network",
        minimum=0.0,
        maximum=0.9,
        step=0.05,
        depends_on="forecast.method",
        depends_value="tcn",
        help="Regularisation; higher values reduce overfitting.",
    ),
    _spec(
        "forecast.tcn.learning_rate",
        "Learning rate",
        kind=FieldKind.FLOAT,
        page=Page.PREDICTION,
        group="Neural network",
        minimum=1e-6,
        decimals=6,
        depends_on="forecast.method",
        depends_value="tcn",
    ),
    _spec(
        "forecast.tcn.batch_size",
        "Batch size",
        kind=FieldKind.INT,
        page=Page.PREDICTION,
        group="Neural network",
        minimum=1,
        depends_on="forecast.method",
        depends_value="tcn",
    ),
    _spec(
        "forecast.tcn.max_epochs",
        "Training epochs",
        kind=FieldKind.INT,
        page=Page.PREDICTION,
        group="Neural network",
        minimum=1,
        depends_on="forecast.method",
        depends_value="tcn",
    ),
    _spec(
        "forecast.tcn.train_split",
        "Training share",
        kind=FieldKind.FLOAT,
        page=Page.PREDICTION,
        group="Neural network",
        minimum=0.1,
        maximum=0.99,
        step=0.05,
        depends_on="forecast.method",
        depends_value="tcn",
    ),
]

# ------------------------------------------------------------------ retrain

_RETRAIN: list[FieldSpec] = [
    _spec(
        "retrain.interactive",
        "Choose regimes by hand",
        kind=FieldKind.BOOL,
        page=Page.REFINEMENT,
        group="Refinement",
        tier=Tier.SIMPLE,
        help="Pause each round and let you pick which regime and columns to split, "
        "guided by the heatmap.",
    ),
    _spec(
        "retrain.score_method",
        "How to rank regimes",
        kind=FieldKind.ENUM,
        enum=RetrainScoreMethod,
        page=Page.REFINEMENT,
        group="Refinement",
        tier=Tier.SIMPLE,
        help="The score that decides which regime looks least homogeneous. "
        "The threshold below is in this score's own units, so retune it when you switch.",
    ),
    _spec(
        "retrain.score",
        "Scorer options",
        kind=FieldKind.KEY_VALUE,
        page=Page.REFINEMENT,
        group="Refinement",
        help="Extra arguments for the chosen scorer. Usually empty.",
    ),
    _spec(
        "retrain.threshold_mode",
        "How to read the stop score",
        kind=FieldKind.ENUM,
        enum=RetrainThresholdMode,
        page=Page.REFINEMENT,
        group="Refinement",
        tier=Tier.SIMPLE,
        help="Fixed cutoff compares the worst heatmap cell with the number below, "
        "in that score's units. Multiple of the median compares it with that "
        "number times the median cell, so the cutoff scales with the heatmap.",
    ),
    _spec(
        "retrain.threshold",
        "Stop when score falls below",
        kind=FieldKind.FLOAT,
        page=Page.REFINEMENT,
        group="Refinement",
        tier=Tier.SIMPLE,
        minimum=0.0,
        decimals=6,
        help="With a fixed cutoff, refinement stops once the worst cell is at or "
        "below this number (units follow the ranking method). With a multiple "
        "of the median, it stops once the worst cell is at or below this many "
        "times the median cell.",
    ),
    _spec(
        "retrain.max_iter",
        "Maximum rounds",
        kind=FieldKind.INT,
        page=Page.REFINEMENT,
        group="Refinement",
        tier=Tier.SIMPLE,
        minimum=1,
        help="Hard cap on refinement rounds. Each round re-runs detection on a slice, "
        "so keep this small while exploring.",
    ),
    _spec(
        "retrain.num_worst_features",
        "Columns per round",
        kind=FieldKind.INT,
        page=Page.REFINEMENT,
        group="Refinement",
        minimum=1,
        help="How many of the worst-fitting columns are used when re-detecting.",
    ),
    _spec(
        "retrain.features",
        "Columns to consider",
        kind=FieldKind.COLUMNS,
        page=Page.REFINEMENT,
        group="Refinement",
        help="Restrict refinement to these columns. Empty considers all.",
    ),
    _spec(
        "retrain.regimes_df",
        "Starting regimes",
        kind=FieldKind.TEXT,
        page=Page.REFINEMENT,
        group="Refinement",
        help="Filled in automatically from the Graph 1 result; not edited here.",
    ),
]

ALL_SPECS: tuple[FieldSpec, ...] = tuple(
    _ALGO + _TEST + _METRICS + _LOG + _STAGES + _FORECAST + _RETRAIN
)

_BY_PATH: dict[str, FieldSpec] = {s.path: s for s in ALL_SPECS}

#: Paths the GUI intentionally manages outside the per-field forms.
MANAGED_ELSEWHERE: frozenset[str] = frozenset(
    {
        "metrics.dir",  # forced to the run folder by the runner
        "metrics.image_dir",  # ditto
        "log.dir",  # ditto
        "retrain.regimes_df",  # seeded from the previous stage's result
    }
)


def spec_for(path: str) -> FieldSpec | None:
    """Lookup by dotted config path."""
    return _BY_PATH.get(path)


def specs_for_page(page: Page) -> list[FieldSpec]:
    """Specs on a page, in declaration order."""
    return [s for s in ALL_SPECS if s.page == page]


def groups_for_page(page: Page) -> list[str]:
    """Ordered, de-duplicated card headings for a page."""
    seen: list[str] = []
    for s in specs_for_page(page):
        if s.group and s.group not in seen:
            seen.append(s.group)
    return seen


def specs_in_group(page: Page, group: str) -> list[FieldSpec]:
    return [s for s in specs_for_page(page) if s.group == group]


def covered_paths() -> set[str]:
    """Every config path the GUI can set, including managed-elsewhere ones."""
    return set(_BY_PATH) | set(MANAGED_ELSEWHERE)


# ------------------------------------------------------------ source fields

#: Per-source-type form definitions for the Data page. Extra keys not listed
#: here remain reachable through each source's "Additional settings" table.
SOURCE_FIELDS: dict[str, list[FieldSpec]] = {
    str(SourceType.SYNTHETIC): [
        _spec(
            "case",
            "Pattern",
            kind=FieldKind.TEXT,
            tier=Tier.SIMPLE,
            help="jump, correlated, piecewise, or crisis.",
        ),
        _spec(
            "regimes",
            "Number of regimes",
            kind=FieldKind.INT,
            tier=Tier.SIMPLE,
            minimum=1,
        ),
        _spec(
            "features",
            "Number of columns",
            kind=FieldKind.INT,
            tier=Tier.SIMPLE,
            minimum=1,
        ),
        _spec(
            "durations",
            "Regime lengths",
            kind=FieldKind.TEXT,
            help="'uniform' for equal-length regimes, or 'random'.",
        ),
        _spec(
            "regime_params",
            "Regime parameters",
            kind=FieldKind.TEXT,
            help="'random' draws each regime's statistics randomly.",
        ),
        _spec("seed", "Random seed", kind=FieldKind.INT, tier=Tier.SIMPLE),
    ],
    str(SourceType.FAKER): [
        _spec(
            "kind",
            "Data shape",
            kind=FieldKind.TEXT,
            tier=Tier.SIMPLE,
            help="'yields' for a synthetic curve panel, 'hmm_panel' for a hidden-Markov panel.",
        ),
        _spec(
            "n_days", "Number of days", kind=FieldKind.INT, tier=Tier.SIMPLE, minimum=2
        ),
        _spec(
            "n_years",
            "Number of years",
            kind=FieldKind.FLOAT,
            minimum=0.1,
            help="Used by the hidden-Markov panel instead of days.",
        ),
        _spec("n_features", "Number of columns", kind=FieldKind.INT, minimum=1),
        _spec(
            "n_regimes",
            "Number of regimes",
            kind=FieldKind.INT,
            tier=Tier.SIMPLE,
            minimum=1,
        ),
        _spec(
            "n_repeating",
            "Repeating regimes",
            kind=FieldKind.INT,
            minimum=0,
            help="How many regimes recur later in the series.",
        ),
        _spec("start", "Start date", kind=FieldKind.TEXT, help="YYYY-MM-DD."),
        _spec("seed", "Random seed", kind=FieldKind.INT, tier=Tier.SIMPLE),
        _spec(
            "sources", "Sources", kind=FieldKind.STRING_LIST, help="e.g. USA, DEU, ITA"
        ),
        _spec("tenors", "Tenors", kind=FieldKind.STRING_LIST),
        _spec("fx_pairs", "FX pairs", kind=FieldKind.STRING_LIST),
        _spec(
            "include_labels",
            "Include true regime labels",
            kind=FieldKind.BOOL,
            help="Keeps the generator's ground-truth column for comparison.",
        ),
    ],
    str(SourceType.CSV): [
        _spec("path", "CSV file", kind=FieldKind.FILE, tier=Tier.SIMPLE),
        _spec(
            "date_column",
            "Date column",
            kind=FieldKind.TEXT,
            tier=Tier.SIMPLE,
            help="Name of the column holding dates.",
        ),
        _spec(
            "columns",
            "Columns to use",
            kind=FieldKind.STRING_LIST,
            help="Leave empty to use every non-date column.",
        ),
        _spec("start_date", "From date", kind=FieldKind.TEXT, tier=Tier.SIMPLE),
        _spec("end_date", "To date", kind=FieldKind.TEXT, tier=Tier.SIMPLE),
        _spec("sep", "Separator", kind=FieldKind.TEXT),
        _spec("encoding", "File encoding", kind=FieldKind.TEXT),
    ],
    str(SourceType.PARQUET): [
        _spec("path", "Parquet file", kind=FieldKind.FILE, tier=Tier.SIMPLE),
        _spec(
            "create_if_missing",
            "Create if missing",
            kind=FieldKind.BOOL,
            help="Generate synthetic data into this path when the file does not exist.",
        ),
        _spec(
            "create_kind",
            "Generated shape",
            kind=FieldKind.TEXT,
            help="'faker_yields' or 'hmm_panel'.",
        ),
        _spec("kind", "Data shape", kind=FieldKind.TEXT),
        _spec("n_days", "Number of days", kind=FieldKind.INT, minimum=2),
        _spec("n_years", "Number of years", kind=FieldKind.FLOAT, minimum=0.1),
        _spec("n_features", "Number of columns", kind=FieldKind.INT, minimum=1),
        _spec("n_regimes", "Number of regimes", kind=FieldKind.INT, minimum=1),
        _spec("n_repeating", "Repeating regimes", kind=FieldKind.INT, minimum=0),
        _spec("start", "Start date", kind=FieldKind.TEXT),
        _spec("seed", "Random seed", kind=FieldKind.INT),
        _spec("include_labels", "Include true regime labels", kind=FieldKind.BOOL),
    ],
    str(SourceType.DUCKDB): [
        _spec("db_path", "Database file", kind=FieldKind.FILE, tier=Tier.SIMPLE),
        _spec(
            "rate_table",
            "Rate table",
            kind=FieldKind.TEXT,
            tier=Tier.SIMPLE,
            help="'zero_rates' or 'par_rates'.",
        ),
        _spec("sources", "Sources", kind=FieldKind.STRING_LIST, tier=Tier.SIMPLE),
        _spec("tenors", "Tenors", kind=FieldKind.STRING_LIST, tier=Tier.SIMPLE),
        _spec("fx_pairs", "FX pairs", kind=FieldKind.STRING_LIST),
        _spec("fx_table", "FX table", kind=FieldKind.TEXT),
        _spec("start_date", "From date", kind=FieldKind.TEXT, tier=Tier.SIMPLE),
        _spec("end_date", "To date", kind=FieldKind.TEXT, tier=Tier.SIMPLE),
        _spec(
            "sql",
            "Custom SQL",
            kind=FieldKind.TEXT,
            help="Advanced: replaces the built-in query. Must return a 'date' column.",
        ),
    ],
    str(SourceType.SQLITE): [
        _spec("db_path", "Database file", kind=FieldKind.FILE, tier=Tier.SIMPLE),
        _spec("rate_table", "Rate table", kind=FieldKind.TEXT, tier=Tier.SIMPLE),
        _spec("sources", "Sources", kind=FieldKind.STRING_LIST, tier=Tier.SIMPLE),
        _spec("tenors", "Tenors", kind=FieldKind.STRING_LIST, tier=Tier.SIMPLE),
        _spec("fx_pairs", "FX pairs", kind=FieldKind.STRING_LIST),
        _spec("fx_table", "FX table", kind=FieldKind.TEXT),
        _spec("start_date", "From date", kind=FieldKind.TEXT, tier=Tier.SIMPLE),
        _spec("end_date", "To date", kind=FieldKind.TEXT, tier=Tier.SIMPLE),
        _spec("sql", "Custom SQL", kind=FieldKind.TEXT),
    ],
}

#: Feature-generation fields, shared by every source type.
FEATURE_GEN_FIELDS: list[FieldSpec] = [
    _spec(
        "generate_features",
        "Build features from raw data",
        kind=FieldKind.BOOL,
        tier=Tier.SIMPLE,
        help="Off uses your columns as they are. On runs the generator below to derive "
        "features (levels, slopes, volatilities...) first.",
    ),
    _spec(
        "feature_generator",
        "Feature builder",
        kind=FieldKind.TEXT,
        tier=Tier.SIMPLE,
        depends_on="generate_features",
        depends_value=True,
        help="Dotted path to the builder, e.g. "
        "gulfstream.data.feature_generation.generate_yield_features.",
    ),
    _spec(
        "feature_generator_kwargs",
        "Builder settings",
        kind=FieldKind.KEY_VALUE,
        depends_on="generate_features",
        depends_value=True,
        help="Arguments passed to the builder, e.g. vol_window: 60.",
    ),
]


def source_specs(source_type: str) -> list[FieldSpec]:
    """Form fields for a source type, followed by the shared generator fields."""
    return list(SOURCE_FIELDS.get(str(source_type), [])) + list(FEATURE_GEN_FIELDS)


def iter_specs() -> Iterable[FieldSpec]:
    return iter(ALL_SPECS)
