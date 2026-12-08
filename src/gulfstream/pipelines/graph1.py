"""Main frontends for Graph 1 core regime detection."""

from __future__ import annotations

import logging
import os
from typing import NoReturn

import polars as pl

from gulfstream.common import frames
from gulfstream.common import logging as logging_config
from gulfstream.common import utils
from gulfstream.common.config import coerce_params
from gulfstream.common.results import SegmentResults
from gulfstream.detection import algorithm as bkpt_algo
from gulfstream.detection import bkpt_selection as bkpt_count_selection
from gulfstream.detection import hyperparams as custom_hyperparameter_selection
from gulfstream.detection import postprocess as output_postprocessing
from gulfstream.detection import stat_tests as bkpt_stat_tests
from gulfstream.detection import time_index as bkpt_timeindexing_conversions
from gulfstream.dimred import dispatcher as dimension_reduction
from gulfstream.features import kernel_map as kernel_feature_mapping
from gulfstream.features import names as feature_name_resolution
from gulfstream.metrics import writers as results_writers
from gulfstream.pipelines._shared import (
    _initialize_results_writer_and_dir,
    _initialize_test_sub_dir,
    _log_missing_columns,
    copy_opt_in_stage_params,
    produce_all_metrics,
)
from gulfstream.pipelines.classical import classical_driver, uses_classical_backend
from gulfstream.pipelines.single_pass import run_single_segmentation_pair

logger = logging.getLogger(__name__)


def _handle_full_feature_map_case(df: pl.DataFrame, params: dict):
    for res in kernel_feature_mapping.feature_map_generator(df, params):
        mapped_dfs = res.dfs
        mapped_df_diffs = res.df_diffs
        mapping_params = {
            "feature_map_kernel_params": res.kernel_params,
            "feature_map_approx_method": res.feature_map_approx_method,
            "num_features": res.num_features,
            "num_mappings": len(mapped_dfs),
        }
        if res.kernel_approx_error:
            mapping_params["kernel_approx_error"] = res.kernel_approx_error
        if res.diff_kernel_params:
            mapping_params["diff_kernel_params"] = res.diff_kernel_params
        yield mapping_params, [mapped_dfs], [mapped_df_diffs]


def _handle_pca_feature_map_case(df: pl.DataFrame, params: dict):
    for res_list in kernel_feature_mapping.pcafeature_map_generator(df, params):
        mapped_dfs = [res.dfs for res in res_list]
        mapped_df_diffs = [res.df_diffs for res in res_list]
        mapping_params = []
        for res in res_list:
            this_pc_params = {
                "feature_map_kernel_params": res.kernel_params,
                "feature_map_approx_method": res.feature_map_approx_method,
                "num_features": res.num_features,
                "num_mappings": res.num_mappings,
            }
            if res.kernel_approx_error:
                this_pc_params["kernel_approx_error"] = res.kernel_approx_error
            if res.diff_kernel_params:
                this_pc_params["diff_kernel_params"] = res.diff_kernel_params
            mapping_params.append(this_pc_params)
        mapping_params = output_postprocessing.combine_params(mapping_params)
        yield mapping_params, mapped_dfs, mapped_df_diffs


CASE_HANDLERS = {
    "full": _handle_full_feature_map_case,
    "iterative_pca": _handle_pca_feature_map_case,
}


def _need_case(case: str, params: dict) -> bool:
    return case in params["algo"].get("recursive_method", [])


def get_dfs_for_case(df: pl.DataFrame, case: str) -> list:
    if case == "full":
        return [df]
    if case == "iterative_pca":
        return [frames.select_features(df, [col]) for col in frames.feature_columns(df)]
    raise ValueError(f"Unknown case {case}.")


def _process_cases(
    case_name: str,
    df: pl.DataFrame,
    df_dimred: pl.DataFrame,
    df_pca: pl.DataFrame | None,
    params: dict,
    misc_params: dict,
    algo_params: dict,
):
    row = misc_params["row"]
    test_num = misc_params["test_num"]
    last_processed: SegmentResults | None = None
    handler = CASE_HANDLERS.get(case_name)
    if handler is None:
        raise ValueError(f"Unknown case: {case_name}.")
    if not _need_case(case_name, params):
        logger.info("Case %s not needed. Skipping.", case_name)
        return row, test_num, last_processed

    dates = bkpt_timeindexing_conversions.get_strs_from_df_index(df)
    dfs = get_dfs_for_case(df_dimred, case_name)

    for items in handler(df_dimred, params):
        df_grids = (items[1], items[2])
        mapped_groups = list(zip(*df_grids))
        search_frames: list[pl.DataFrame] = []
        for i, (mapped_dfs, _mapped_diffs) in enumerate(mapped_groups):
            if mapped_dfs:
                search_frames.append(mapped_dfs[0])
            else:
                search_frames.append(dfs[i])
        if not search_frames:
            search_frames = list(dfs)
        mapping = items[0] if isinstance(items[0], dict) else {}
        method = bkpt_algo._feature_map_method(mapping.get("feature_map_approx_method"))
        for ruptures_params in bkpt_algo.kernel_ruptures_generator(
            search_frames, params, feature_map_method=method
        ):
            for test_params in bkpt_stat_tests.test_param_combos(params):
                for late_algo_params in bkpt_algo.late_algo_param_combos(params):
                    if bkpt_algo._dimred_regime_mismatch(algo_params, late_algo_params):
                        continue
                    case_params = {
                        "test": test_params.copy(),
                        "algo": algo_params.copy(),
                    }
                    case_params["algo"].update(late_algo_params)
                    case_params["algo"].update(items[0])
                    case_params.update(misc_params)
                    case_params.pop("n_grid_cases", None)
                    case_params["row"] = row
                    case_params["test_num"] = test_num

                    results = []
                    logger.info("Starting to test breakpoints (test_num=%s).", test_num)
                    for i, (mapped_dfs, mapped_df_diffs) in enumerate(zip(*df_grids)):
                        case_params["algo"]["ruptures_kernel_params"] = ruptures_params[
                            i
                        ]
                        raw_res = bkpt_algo.find_and_test_bkpts(
                            dfs[i],
                            mapped_dfs,
                            case_params,
                            dates,
                            mapped_df_diffs=mapped_df_diffs,
                            df_pca=df_pca,
                        )
                        results.append(raw_res)

                    combined = output_postprocessing.combine_results(
                        df_dimred.height, results
                    )
                    combined_converted = bkpt_timeindexing_conversions.convert_results(
                        combined, df.height
                    )
                    case_algo_params = case_params["algo"]
                    for (
                        processing_params
                    ) in output_postprocessing.post_processing_params_generator(
                        case_params["test"]["choice"], params
                    ):
                        case_params["algo"] = case_algo_params.copy()
                        case_params["algo"].update(processing_params)
                        processed = output_postprocessing.post_process(
                            res=combined,
                            processing_params=processing_params,
                            params=case_params,
                            length=df.height,
                            df_dimred=df_dimred,
                            mapped_dfs=items[1][0],
                            mapped_df_diffs=items[2][0],
                            df_pca=df_pca,
                        )
                        case_params["metrics"]["image_dir"] = _initialize_test_sub_dir(
                            case_params, misc_params["image_dir"]
                        )
                        results_writers.report_regime_statistics(
                            df, case_params, processed, combined_converted
                        )
                        if case_params["metrics"].get("developer_mode", False):
                            row = results_writers.report_performance(
                                df, case_params, processed, combined_converted
                            )
                        test_num += 1
                        case_params["row"] = row
                        case_params["test_num"] = test_num
                        case_params["robustness"] = params.get("robustness") or {}
                        case_params["stability"] = params.get("stability") or {}
                        case_params["uncertainty"] = params.get("uncertainty") or {}
                        case_params["export"] = params.get("export") or {}
                        case_params["events"] = params.get("events") or {}
                        case_params["_pipeline_params"] = params
                        copy_opt_in_stage_params(case_params, params)
                        produce_all_metrics(df, processed, case_params)
                        misc_params["n_grid_cases"] = (
                            misc_params.get("n_grid_cases", 0) + 1
                        )
                        last_processed = processed
    return row, test_num, last_processed


def _main_driver(df: pl.DataFrame, params: dict, misc_params: dict):
    if uses_classical_backend(params):
        test_num, row, last = classical_driver(df, params, misc_params)
        return test_num, row, last

    if custom_hyperparameter_selection.asked_for_acf_lag_selection(params):
        df_pca = custom_hyperparameter_selection.calculate_pca_for_lag_selection(df)
    else:
        df_pca = None

    test_num = misc_params["test_num"]
    row = misc_params["row"]
    last_processed: SegmentResults | None = None
    for res in dimension_reduction.dimred_generator(df, params):
        df_dimred = res.df
        algo_params = dimension_reduction.get_dimred_param_dict(res)
        for case_name in CASE_HANDLERS:
            algo_params["recursive_method"] = case_name
            try:
                row, test_num, proc = _process_cases(
                    case_name, df, df_dimred, df_pca, params, misc_params, algo_params
                )
                misc_params["row"] = row
                misc_params["test_num"] = test_num
                if proc is not None:
                    last_processed = proc
            except Exception:
                logger.exception("Failed processing case %s.", case_name)
    return test_num, row, last_processed


def run_graph1(df: pl.DataFrame, params: dict) -> SegmentResults | None:
    """Run Graph 1 on a user-supplied feature DF; return the last segmentation.

    A one-combination grid returns that combination's enriched result, so
    enabled ``zscore`` and ``forecast`` are present. A wider grid still
    returns the Hamilton single-pass result. The grid driver writes artifacts
    for every combination either way.
    """
    try:
        params = coerce_params(params)
    except Exception:
        logger.exception("Invalid parameters; aborting.")
        return None
    # Opt-in: learns algo.regimes from the data instead of using the configured
    # value; no-op unless bkpt_selection.enabled is set (see AGENTS/CLAUDE.md).
    try:
        params = bkpt_count_selection.apply_bkpt_selection(df, params)
    except Exception:
        logger.exception(
            "bkpt_selection stage failed; continuing with configured algo.regimes."
        )
    last_result: SegmentResults | None = None
    with logging_config.LoggingContext(
        params["log"]["dir"], log_level=params["log"]["level"]
    ):
        try:
            image_dir, results_writer, template = _initialize_results_writer_and_dir(
                params
            )
        except Exception:
            logger.exception("Failed to initialize results writer and directory.")
            return None

        feat_cols = set(frames.feature_columns(df))
        if isinstance(params["metrics"].get("explainability_features"), dict):
            exp_features = feature_name_resolution.get_column_names(
                params["metrics"].get("explainability_features")
            )
        else:
            exp_features = params["metrics"].get("explainability_features")
        if exp_features:
            missing = [f for f in exp_features if f not in feat_cols]
            if missing:
                logger.warning(
                    "Missing explainability features: %s", ", ".join(missing)
                )

        # Prefer Hamilton single-pass for the returned result (deduped core).
        # Product modes: streaming / panel joint replace the single pass.
        streaming_on = bool((params.get("streaming") or {}).get("enabled"))
        panel_on = bool((params.get("panel") or {}).get("enabled"))
        try:
            if streaming_on:
                from gulfstream.pipelines.streaming import run_streaming_graph1

                last_result = run_streaming_graph1(df, params)
            elif panel_on:
                from gulfstream.pipelines.panel import run_panel_joint_segmentation

                last_result = run_panel_joint_segmentation(df, params)
            else:
                _unproc, last_result = run_single_segmentation_pair(df, params)
        except Exception:
            logger.exception("Graph 1 single-pass / product path failed; continuing.")

        misc_params = {
            "test_num": 0,
            "row": 0,
            "results_writer": results_writer,
            "image_dir": image_dir,
            "template": template,
            "metrics": params["metrics"],
            "data_params": {},
            "n_grid_cases": 0,
        }
        # Skip the full algo grid when streaming/panel owns the result (keeps smoke fast).
        if streaming_on or panel_on:
            if last_result is not None:
                case_params = {
                    **params,
                    "_pipeline_params": params,
                    "metrics": {
                        **params.get("metrics", {}),
                        "image_dir": image_dir or params.get("metrics", {}).get("dir"),
                    },
                }
                last_result = produce_all_metrics(df, last_result, case_params)
        else:
            _tn, _row, grid_last = _main_driver(df, params, misc_params)
            single_combo = misc_params.get("n_grid_cases") == 1
            if grid_last is not None and (
                single_combo or last_result is None or not list(last_result.bkpts or [])
            ):
                last_result = grid_last

        if results_writer is not None:
            results_writer.close()
        if image_dir is not None:
            utils.generate_gallery(image_dir)
        logger.info("Done. Outputs in %s", image_dir)
    return last_result
