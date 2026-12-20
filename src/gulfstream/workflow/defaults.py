"""Runnable starting points for a new workflow.

A bare :class:`~gulfstream.common.config.Config` validates but does not detect:
``feature_map_kernel_params`` and ``ruptures_kernel_params`` default to empty
lists, and the kernel_ruptures backend needs at least one kernel spec. These
defaults mirror ``config/graph1/default_core.yaml`` so a user who opens the app
and presses Run gets breakpoints, not an empty result.
"""

from __future__ import annotations

import copy
from typing import Any

from gulfstream.common.config import Config
from gulfstream.common.options import (
    DetectionBackend,
    DimredMethod,
    FeatureMapApprox,
    GammaMethod,
    HyperparamMethod,
    KernelName,
    MetricsMode,
    PostProcessing,
    RankSelection,
    RecursiveMethod,
    RetrainScoreMethod,
    RetrainThresholdMode,
    SearchMethod,
    StatTest,
)

DEFAULT_KERNEL: dict[str, Any] = {
    "kernel": str(KernelName.RBF),
    "gamma_method": str(GammaMethod.MEDIAN),
}

_GRAPH1: dict[str, Any] = {
    "algo": {
        "dimred": [str(DimredMethod.PCA)],
        "rank_selection_method": [str(RankSelection.EXPLAINED_VARIANCE)],
        "threshold": [0.9],
        "recursive_method": [str(RecursiveMethod.FULL)],
        "depth": [2],
        "search_method": [str(SearchMethod.DYNP)],
        "detection_backend": [str(DetectionBackend.KERNEL_RUPTURES)],
        "feature_map_approx_method": [str(FeatureMapApprox.RFF)],
        "feature_map_kernel_params": [dict(DEFAULT_KERNEL)],
        "ruptures_kernel_params": [dict(DEFAULT_KERNEL)],
        "num_features": [50],
        "num_mappings": [1],
        # chisle: [] keeps the workflow seed broadcast (bundle.resolved_stage_config) live
        "random_state": [],
        "post_processing_method": [str(PostProcessing.MAJORITY_VOTING)],
        "min_regime_length": [20],
        "include_last_regime": [False],
    },
    "test": {
        "choice": [str(StatTest.MMD_NO_TS)],
        "lag": [{"method": str(HyperparamMethod.USER_SPECIFIED), "lag": 5}],
        "window": [{"method": str(HyperparamMethod.USER_SPECIFIED), "window": 40}],
        "sample_size": [
            {"method": str(HyperparamMethod.USER_SPECIFIED), "num_samples": 40}
        ],
        "significance_level": [0.05],
    },
    "metrics": {
        "mode": str(MetricsMode.WRITE),
        "plot": True,
        "num_samples": 100,
        "num_features": 5,
        "num_components": 3,
        "num_shap": 5,
        "num_top_features_for_distances": 5,
        "exp_tree_accuracy": [0.9],
        "warn_threshold": 0.5,
    },
    "log": {"level": "INFO"},
}

_RETRAIN: dict[str, Any] = {
    "interactive": False,
    "features": ["__auto__"],
    "num_worst_features": 5,
    "score_method": str(RetrainScoreMethod.MSE_TO_MEAN),
    "score": {},
    "threshold_mode": str(RetrainThresholdMode.ABSOLUTE),
    "threshold": 0.01,
    "max_iter": 10,
}


def default_graph1_params() -> dict[str, Any]:
    """A minimal configuration that actually produces breakpoints."""
    return Config.model_validate(copy.deepcopy(_GRAPH1)).to_params()


def default_graph2_params() -> dict[str, Any]:
    """Graph 1 defaults plus a ``retrain`` section for iterative refinement."""
    raw = copy.deepcopy(_GRAPH1)
    raw["retrain"] = copy.deepcopy(_RETRAIN)
    return Config.model_validate(raw).to_params()


def default_source() -> dict[str, Any]:
    """Synthetic three-regime jump data — works with no files or database."""
    return {
        "type": "synthetic",
        "case": "jump",
        "regimes": 3,
        "features": 4,
        "durations": "uniform",
        "regime_params": "random",
        "seed": 42,
    }
