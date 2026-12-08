"""Canonical option enums for gulfstream configuration.

Single source of truth for every string-valued option that appears in YAML
configs. All enums are ``StrEnum`` so existing YAML string values keep working
unchanged, and enum members compare equal to their string values.
"""

from __future__ import annotations

from enum import StrEnum


class DimredMethod(StrEnum):
    """Dimensionality-reduction methods accepted by ``algo.dimred``."""

    PCA = "pca"
    KPCA = "kpca"
    RAW = "raw"
    DMD = "dmd"
    TSNE = "tsne"
    UMAP = "umap"
    ICA = "ica"
    FPCA = "fpca"
    NELSON_SIEGEL = "nelson_siegel"
    DYNAMIC_FACTOR = "dynamic_factor"
    DIEBOLD_LI = "diebold_li"
    SPARSE_PCA = "sparse_pca"
    ROBUST_PCA = "robust_pca"
    AUTOENCODER = "autoencoder"
    BAYESIAN_GMM = "bayesian_gmm"
    HMM = "hmm"
    KMEANS = "kmeans"
    HDBSCAN = "hdbscan"
    OPTICS = "optics"
    MSAR = "msar"
    WASSERSTEIN = "wasserstein"
    RUPTURES = "ruptures"
    TFT = "tft"


class RankSelection(StrEnum):
    """Rank-selection methods for classical dimred (``algo.rank_selection_method``)."""

    ENTROPY = "entropy"
    EXPLAINED_VARIANCE = "explained_variance"
    SVHT = "svht"
    USER_SPECIFIED = "user_specified"


class PermutationScheme(StrEnum):
    """Null used by permutation breakpoint tests (``test.permutation.scheme``)."""

    IID = "iid"
    BLOCK = "block"
    AR1 = "ar1"


class OnFewBlocks(StrEnum):
    """Reaction to a block null with too few blocks (``test.permutation.on_few_blocks``)."""

    WARN = "warn"
    WIDEN = "widen"


class MultipleTesting(StrEnum):
    """Cross-candidate p-value correction (``test.multiple_testing``)."""

    NONE = "none"
    BH = "bh"


class SelectionNull(StrEnum):
    """Null for the split the search chose (``test.selection_null``)."""

    NONE = "none"
    SEARCH = "search"


class StatTest(StrEnum):
    """Breakpoint validation tests (``test.choice``)."""

    MMD_NO_TS = "mmd_no_ts"
    MMD_TS = "mmd_ts"
    MMD_PERM = "mmd_perm"
    MMD_UNBIASED = "mmd_unbiased"
    MMD_LINEAR = "mmd_linear"
    ENERGY_DISTANCE = "energy_distance"
    HOTELLING_T2 = "hotelling_t2"
    MULTIVARIATE_CUSUM = "multivariate_cusum"
    KS_PCA = "ks_pca"


class SearchMethod(StrEnum):
    """Candidate breakpoint search algorithms (``algo.search_method``)."""

    DYNP = "dynp"
    PELT = "pelt"
    BINSEG = "binseg"
    BOTTOMUP = "bottomup"
    WBS = "wbs"
    BOCPD = "bocpd"
    MOSUM = "mosum"
    KCP = "kcp"


class DetectionBackend(StrEnum):
    """Graph 1 / Graph 2 detection backend (``algo.detection_backend``)."""

    KERNEL_RUPTURES = "kernel_ruptures"
    CLASSICAL = "classical"


class MsVarMethod(StrEnum):
    """Likelihood used by ``ms_var`` (``algo.ms_var_method``).

    ``hamilton`` is a Markov-switching VAR(1) fitted by EM. ``stacked_hmm`` is
    the diagonal Gaussian HMM on lagged principal components.
    """

    HAMILTON = "hamilton"
    STACKED_HMM = "stacked_hmm"


class VolLabeling(StrEnum):
    """How ``garch`` and ``stochastic_vol`` turn log volatility into states.

    ``quantile`` cuts ``log σ̂`` at equal-count thresholds. ``hmm`` fits a
    K-state Gaussian HMM and takes its Viterbi path.
    """

    QUANTILE = "quantile"
    HMM = "hmm"


class BootstrapScheme(StrEnum):
    """How uncertainty bands resample the series (``uncertainty.bootstrap_scheme``).

    ``circular`` draws blocks from the whole series and wraps at the ends.
    ``within_regime`` draws blocks only inside each baseline regime and
    stitches those regimes back in their original order. Those replicates
    contain the baseline break by construction.
    """

    CIRCULAR = "circular"
    WITHIN_REGIME = "within_regime"


class ProfileVariance(StrEnum):
    """Noise variance of the profile band (``uncertainty.profile_variance``).

    ``iid`` uses the residual variance. ``long_run`` scales it by
    ``(1 + rho) / (1 - rho)`` from the residual lag-1 autocorrelation.
    """

    IID = "iid"
    LONG_RUN = "long_run"


class ClassicalDetector(StrEnum):
    """Hard-label classical detectors (``algo.regime_detection_algorithm``)."""

    BAYESIAN_GMM = "bayesian_gmm"
    HMM = "hmm"
    KMEANS = "kmeans"
    HDBSCAN = "hdbscan"
    OPTICS = "optics"
    MSAR = "msar"
    RUPTURES = "ruptures"
    WASSERSTEIN = "wasserstein"
    JUMP_MODEL = "jump_model"
    STICKY_HDP_HMM = "sticky_hdp_hmm"
    GARCH = "garch"
    MS_VAR = "ms_var"
    STOCHASTIC_VOL = "stochastic_vol"
    CHANGE_IN_COVARIANCE = "change_in_covariance"


class PostProcessing(StrEnum):
    """Breakpoint post-processing methods (``algo.post_processing_method``)."""

    MAJORITY_VOTING = "majority_voting"
    INTERVAL_OVERLAP = "interval_overlap"
    INTERVAL_OVERLAP_EFFICIENT = "interval_overlap_efficient"
    NO_POST_PROCESSING = "nopost_processing"
    NEIGHBOR_COMPARISON = "neighbor_comparison"
    LAG_INTERVAL = "lag_interval"
    ENTROPY = "entropy"


class FeatureMapApprox(StrEnum):
    """Kernel feature-map approximations (``algo.feature_map_approx_method``)."""

    RFF = "rff"
    NYSTROEM = "nystroem"
    RAW = "raw"


class KernelName(StrEnum):
    """Kernel names used by feature maps / kPCA / ruptures costs."""

    RBF = "rbf"
    LAPLACIAN = "laplacian"
    CHI2 = "chi2"
    POLY = "poly"
    SIGMOID = "sigmoid"
    ADDITIVE_CHI2 = "additive_chi2"
    LINEAR = "linear"
    COSINE = "cosine"


class GammaMethod(StrEnum):
    """RBF bandwidth heuristics (``gamma_method`` / ``gamma`` string values)."""

    USER_SPECIFIED = "user_specified"
    MEDIAN = "median"
    SK_SCALE = "sk_scale"
    TOTAL_VARIANCE = "total_variance"
    UNSCALED_MAX_VARIANCE = "unscaled_max_variance"
    MAX_VARIANCE = "max_variance"


class MetricsMode(StrEnum):
    """Output modes for plots and reports (``metrics.mode``)."""

    DISPLAY = "display"
    WRITE = "write"
    DISPLAY_AND_WRITE = "display_and_write"

    @property
    def writes(self) -> bool:
        return self in (MetricsMode.WRITE, MetricsMode.DISPLAY_AND_WRITE)

    @property
    def displays(self) -> bool:
        return self in (MetricsMode.DISPLAY, MetricsMode.DISPLAY_AND_WRITE)


class RecursiveMethod(StrEnum):
    """Graph 1 case dispatch (``algo.recursive_method``)."""

    FULL = "full"
    ITERATIVE_PCA = "iterative_pca"


class HyperparamMethod(StrEnum):
    """Selection methods for test hyperparameters (lag / window / sample_size)."""

    USER_SPECIFIED = "user_specified"
    ACF_DECAY = "acf_decay"
    PROPORTIONAL = "proportional"
    ESS = "ess"


class SourceType(StrEnum):
    """Data source types (``type`` in source YAML)."""

    SYNTHETIC = "synthetic"
    FAKER = "faker"
    PARQUET = "parquet"
    DUCKDB = "duckdb"
    SQLITE = "sqlite"
    CSV = "csv"


class RegimeClusterAlgorithm(StrEnum):
    """Post-information regime clustering (``metrics.regime_cluster_algorithms``)."""

    KMEANS = "kmeans"
    HDBSCAN = "hdbscan"
    OPTICS = "optics"


class RetrainThresholdMode(StrEnum):
    """How Graph 2 compares the heatmap to ``retrain.threshold``.

    ``absolute`` stops when the worst cell is at or below ``threshold``
    (score units). ``relative`` stops when that cell is at or below
    ``threshold`` times the median cell.
    """

    ABSOLUTE = "absolute"
    RELATIVE = "relative"


class RetrainScoreMethod(StrEnum):
    """Graph 2 feature×regime retrain heatmap scorers (``retrain.score_method``)."""

    MSE_TO_MEAN = "mse_to_mean"
    MAD_TO_MEDIAN = "mad_to_median"
    MSE_ON_DIFF = "mse_on_diff"
    FACTOR_RESIDUAL = "factor_residual"
    HOTELLING_WITHIN = "hotelling_within"
    CUSUM_INTENSITY = "cusum_intensity"
    ENERGY_SPLIT = "energy_split"
    MMD_SPLIT = "mmd_split"


class ZScoreMethod(StrEnum):
    """Regime-aware z-vector whitening method (``zscore.method``)."""

    COVARIANCE_AWARE = "covariance_aware"
    MAHALANOBIS_WEIGHTS = "mahalanobis_weights"
    MIXTURE = "mixture"
    POOLED = "pooled"


class BkptSelectionMethod(StrEnum):
    """Breakpoint-count learning method (``bkpt_selection.method``)."""

    ELBOW = "elbow"
    LASSO = "lasso"


class ForecastMethod(StrEnum):
    """Post-regime forecasting backend (``forecast.method``)."""

    XGBOOST = "xgboost"
    TCN = "tcn"


def values(enum_cls: type[StrEnum]) -> list[str]:
    """Plain string values of an option enum (for messages and validators)."""
    return [str(m) for m in enum_cls]
