"""Prep dirs, heatmaps, and finalize reporting for Graph 2."""

from __future__ import annotations

import copy
import datetime as dt
import logging
import os

import numpy as np
import polars as pl

from gulfstream.common import utils
from gulfstream.common.results import SegmentResults
from gulfstream.detection import time_index as bkpt_timeindexing_conversions
from gulfstream.metrics import insights as post_information_visualization
from gulfstream.metrics import writers as results_writers
from gulfstream.pipelines._shared import produce_all_metrics

logger = logging.getLogger(__name__)


def _retrain_prep_dir(params: dict) -> tuple[str, str]:
    """Create ``metrics.dir/bkpt_tests_{ts}/0/`` for heatmaps and gallery."""
    metrics_dir = params.get("metrics", {}).get("dir")
    if not metrics_dir:
        raise ValueError(
            "You must provide a path to a directory for saving test results."
        )
    os.makedirs(metrics_dir, exist_ok=True)
    current_time = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    image_dir = os.path.join(metrics_dir, f"bkpt_tests_{current_time}")
    os.makedirs(image_dir, exist_ok=True)
    try:
        relative_dir = os.path.relpath(image_dir, start=os.getcwd())
    except ValueError:
        # Windows: no relative path exists across drives (output on D:, cwd on C:).
        relative_dir = image_dir
    sub_dir = os.path.join(image_dir, "0")
    os.makedirs(sub_dir, exist_ok=True)
    return relative_dir, sub_dir


def _heatmap_helper(
    df: pl.DataFrame,
    bkpts: list[int],
    iters: int,
    image_dir: str,
    *,
    score_method: str = "mse_to_mean",
    score_kwargs: dict | None = None,
) -> tuple[np.ndarray, tuple[int, int], object]:
    from gulfstream.metrics import regime_scores

    score_kwargs = score_kwargs or {}
    meta = regime_scores.score_meta(score_method)
    logger.info("Generating %s error matrix.", meta["log_name"])
    loss_matrix = regime_scores.score_feature_regime(
        df, bkpts, score_method, **score_kwargs
    )
    # mse_to_mean keeps the classical ``..._avg_feature_L2`` gallery name.
    name = f"retrain_iteration_{iters}_{meta['gallery_suffix']}"
    plot = post_information_visualization.draw_error_heatmaps(
        loss_matrix,
        df,
        bkpts,
        title=f"Retrain {iters}: {meta['title']}",
        cbar_label=meta["cbar"],
        mode="write",
        img_dir=image_dir,
        gallery_filename=name,
    )
    logger.info(
        "Saved error matrix to %s.", image_dir + utils.img_gallery_filename(name)
    )
    return (
        loss_matrix,
        tuple(np.unravel_index(np.argmax(loss_matrix), loss_matrix.shape)),
        plot,
    )


def _finalize_results(
    df_full: pl.DataFrame,
    params: dict,
    *,
    unprocessed_bkpts: list[int],
    processed_bkpts: list[int],
    invalid_bkpts: list[int],
    unproc_bkpt_stats: dict,
    bkpt_stats: dict,
    bkpt_index_dict: dict,
    relative_dir: str,
    image_dir: str,
    collected_plots: dict | None = None,
) -> SegmentResults:
    mode = params["metrics"].get("mode", "write")
    plot = params["metrics"].get("plot", False)
    params_copy = copy.deepcopy(params)
    params_copy["metrics"] = dict(params["metrics"])
    params_copy["row"] = 0
    params_copy["test_num"] = 0

    if mode in ("write", "display_and_write"):
        params_copy["metrics"]["image_dir"] = image_dir
        results_sheet_name = os.path.join(image_dir, "results.xlsx")
        import pandas as pd

        params_copy["results_writer"] = pd.ExcelWriter(
            results_sheet_name, engine="openpyxl"
        )
        params_copy["template"] = results_writers.write_results_header(
            params_copy, params_copy["results_writer"]
        )
    else:
        params_copy["metrics"]["image_dir"] = None
        params_copy["results_writer"] = None
        params_copy["template"] = None

    unproc_res = SegmentResults(
        bkpts=sorted(unprocessed_bkpts),
        invalid_bkpts=sorted(invalid_bkpts),
        stats=unproc_bkpt_stats,
        hierarchy={},
        labels=bkpt_timeindexing_conversions.bkpts_to_labels(
            sorted(unprocessed_bkpts), df_full.height
        ),
        params=params_copy,
    )
    # Use merged processed_bkpts (not the seed list alone).
    proc_res = SegmentResults(
        bkpts=sorted(processed_bkpts),
        invalid_bkpts=sorted(invalid_bkpts),
        stats=bkpt_stats,
        hierarchy=dict(bkpt_index_dict),
        labels=bkpt_timeindexing_conversions.bkpts_to_labels(
            sorted(processed_bkpts), df_full.height
        ),
        params=params_copy,
        plots=dict(collected_plots or {}),
    )

    results_writers.report_regime_statistics(df_full, params_copy, proc_res, unproc_res)
    if params_copy["metrics"].get("developer_mode", False):
        results_writers.report_performance(df_full, params_copy, proc_res, unproc_res)

    # Always run, as Graph 1 does: produce_all_metrics gates its own plotting on
    # metrics.plot, but also owns robustness, stability, uncertainty, z-scores,
    # forecasting, and export/events. Skipping it when plot=false silently
    # disabled every one of those stages.
    if plot:
        logger.info("Producing all explainability and visualization tools.")
    # Ensure nested stages see robustness/stability toggles on params_copy.
    params_copy["robustness"] = params.get("robustness") or {}
    params_copy["stability"] = params.get("stability") or {}
    proc_res = produce_all_metrics(df_full, proc_res, params_copy)

    if params_copy.get("results_writer") is not None:
        params_copy["results_writer"].close()

    if relative_dir is not None:
        utils.generate_gallery(relative_dir)

    return proc_res
