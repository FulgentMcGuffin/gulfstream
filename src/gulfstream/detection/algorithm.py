"""Recursive ruptures + statistical testing for candidate breakpoints."""

from __future__ import annotations

import logging
import time
from typing import Any, Iterator

import numpy as np
import polars as pl
import ruptures as rpt

from gulfstream.common import frames
from gulfstream.common import utils
from gulfstream.common.options import (
    FeatureMapApprox,
    KernelName,
    SearchMethod,
    StatTest,
)
from gulfstream.common.results import SegmentResults
from gulfstream.detection import hyperparams as hyperparameter_selection
from gulfstream.detection import stat_tests as bkpt_stat_tests
from gulfstream.metrics.evaluation import fdr_control_breakpoints

logger = logging.getLogger(__name__)


def _feature_map_method(value: object) -> str | None:
    """First feature-map name from a scalar, list, or per-PC tuple."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None:
        return None
    return str(value)


def _implicit_ruptures_kernel(feature_map_method: str | None) -> dict:
    """Cost kernel used when ``ruptures_kernel_params`` is omitted.

    A non-raw feature map is already φ. ℓ2 on those columns is the default.
    ``raw`` (and an unset method) keeps the historical RBF cost.
    """
    if feature_map_method is not None and feature_map_method != FeatureMapApprox.RAW:
        return {"kernel": str(KernelName.LINEAR)}
    return {"kernel": str(KernelName.RBF)}


def _ruptures_kernel_spec(algo: dict, *, feature_map_method: str | None = None) -> dict:
    """User kernel spec, or the implicit cost kernel when the field is empty."""
    raw = algo.get("ruptures_kernel_params", None)
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not raw:
        method = feature_map_method
        if method is None:
            method = _feature_map_method(algo.get("feature_map_approx_method"))
        return _implicit_ruptures_kernel(method)
    return dict(raw)


def _resolve_ruptures_gamma(df: pl.DataFrame, kernel_params: dict) -> dict:
    """Fill an RBF γ from ``df``, the frame the search will split.

    ``df`` is the mapped segment passed to ruptures, not the reduced frame.
    A numeric γ with ``gamma_method: user_specified`` is left unchanged.
    """
    params = dict(kernel_params)
    if params.get("kernel") != "rbf":
        return params
    method = params.get("gamma_method")
    if method == "user_specified":
        return params
    if method in ("median", "sk_scale") or isinstance(params.get("gamma"), str):
        gamma_src = method if method in ("median", "sk_scale") else params["gamma"]
        params["gamma"] = utils._calculate_bandwidth(df, gamma_src)
    return params


def kernel_ruptures_generator(
    dfs: list[pl.DataFrame],
    params: dict,
    *,
    feature_map_method: str | None = None,
) -> Iterator[list[dict]]:
    """Yield lists of ruptures kernel params (one entry per search frame).

    ``dfs`` are the mapped frames the search splits. An omitted
    ``ruptures_kernel_params`` becomes ℓ2 on φ when the feature map is not
    ``raw``. An explicit spec is kept, and its RBF γ is the heuristic on
    ``dfs``.
    """
    algo = params.get("algo", {})
    options = algo.get("ruptures_kernel_params") or []
    if not isinstance(options, list):
        options = [options]
    if not options:
        method = feature_map_method
        if method is None:
            method = _feature_map_method(algo.get("feature_map_approx_method"))
        options = [_implicit_ruptures_kernel(method)]
    for opt in options:
        yield [_resolve_ruptures_gamma(df, opt) for df in dfs]


def _sweep_values(raw: object) -> list[Any]:
    """One grid value per entry. Missing or empty is a single unset sentinel."""
    if raw is None or raw == []:
        return [None]
    if not isinstance(raw, list):
        return [raw]
    return raw


def late_algo_param_combos(params: dict) -> Iterator[dict]:
    """Depth × search × regime-count × break-cap grid for one kernel case.

    An empty ``algo.regimes`` is omitted. Each listed count is still one
    case so a model-based dimred draw can be paired with its own rank.
    ``algo.regimes`` is not a kernel-search cap. An empty ``algo.max_breaks``
    is omitted, which leaves the search uncapped. Each listed cap is one case.
    """
    depths = params["algo"].get("depth", [1])
    search_methods = params["algo"].get("search_method", [SearchMethod.DYNP])
    regimes = _sweep_values(params["algo"].get("regimes"))
    caps = _sweep_values(params["algo"].get("max_breaks"))
    for depth in depths:
        for search in search_methods:
            for regime in regimes:
                for cap in caps:
                    combo = {"depth": depth, "search_method": search}
                    if regime is not None:
                        combo["regimes"] = int(regime)
                    if cap is not None:
                        combo["max_breaks"] = int(cap)
                    yield combo


def _dimred_regime_mismatch(dimred_algo: dict, late: dict) -> bool:
    """True when a regime-based dimred draw does not match this sweep value.

    K-means, HMM, and the other model-based reductions already loop
    ``algo.regimes``. Pair each draw with its own count. A PCA draw has
    no regime rank, so every sweep value runs.
    """
    if dimred_algo.get("rank_selection_method") != "regimes":
        return False
    rank = dimred_algo.get("rank")
    if rank is None:
        return False
    late_regime = late.get("regimes")
    if late_regime is None:
        return False
    return int(late_regime) != int(rank)


def _accepted_break_cap(algo: dict) -> int | None:
    """Maximum accepted breaks from ``algo.max_breaks``, or None when unset.

    An empty list leaves the recursion uncapped. A list uses its first
    entry; the grid yields one count per case. ``0`` accepts nothing.
    ``algo.regimes`` is the classical state count and is not read here.
    """
    raw = algo.get("max_breaks")
    if raw is None or raw == []:
        return None
    if isinstance(raw, (list, tuple)):
        if not raw:
            return None
        raw = raw[0]
    count = int(raw)
    if count < 0:
        return None
    return count


def _cost_and_params(kernel_params: dict) -> tuple[str, dict | None]:
    model = kernel_params.get("kernel", "rbf")
    cost = "rbf" if model == "rbf" else "l2"
    if cost == "rbf":
        return cost, {"gamma": float(kernel_params.get("gamma", 1.0))}
    return cost, None


def _strongest_cost_reduction(
    signal: np.ndarray,
    cost: str,
    cost_params: dict | None,
    bkpts: list[int],
) -> int | None:
    """Index in ``bkpts`` whose single split reduces the ruptures cost the most.

    Ties keep the earlier index. The terminal index ``n`` is ignored.
    """
    series = np.asarray(signal, dtype=float)
    if series.ndim == 1:
        series = series.reshape(-1, 1)
    n = int(series.shape[0])
    usable: list[int] = []
    for raw in bkpts:
        index = int(raw)
        if 0 < index < n - 1 and index not in usable:
            usable.append(index)
    if not usable:
        return None
    if len(usable) == 1:
        return usable[0]
    model = rpt.costs.cost_factory(model=cost, **(cost_params or {})).fit(series)
    base = float(model.error(0, n))
    best = usable[0]
    best_gain = float("-inf")
    for index in usable:
        gain = base - float(model.error(0, index)) - float(model.error(index, n))
        if gain > best_gain or (gain == best_gain and index < best):
            best_gain = gain
            best = index
    return best


def candidate_breakpoints(
    signal: np.ndarray,
    kernel_params: dict,
    *,
    search_method: str = SearchMethod.DYNP,
    min_size: int = 10,
    algo_params: dict | None = None,
    n_bkps: int | None = None,
) -> list[int]:
    """Find candidate breakpoints via Dynp, PELT, Binseg, BottomUp, WBS, BOCPD, MOSUM, or KCP.

    ``dynp`` is exact dynamic programming (``ruptures.Dynp``) for ``n_bkps``
    breaks. That is the historical one-break recursion. When ``n_bkps`` is 1,
    PELT, WBS, BOCPD, and MOSUM run as themselves and return one candidate:
    the largest ruptures cost reduction (PELT, and WBS when it proposes more
    than one), the highest run-length-0 posterior (BOCPD), or the largest
    MOSUM statistic.
    """
    from gulfstream.detection import search as search_mod

    cost, cost_params = _cost_and_params(kernel_params)
    method = str(search_method).lower()
    n = len(signal)
    algo_params = algo_params or {}
    n_bkps = max(1, n // 50) if n_bkps is None else max(1, int(n_bkps))
    try:
        if method == SearchMethod.BINSEG:
            algo = rpt.Binseg(model=cost, params=cost_params, min_size=min_size, jump=5)
            bkpts = algo.fit_predict(signal, n_bkps=n_bkps)
        elif method == SearchMethod.BOTTOMUP:
            algo = rpt.BottomUp(
                model=cost, params=cost_params, min_size=min_size, jump=5
            )
            bkpts = algo.fit_predict(signal, n_bkps=n_bkps)
        elif method == SearchMethod.WBS or method == "wbs":
            wbs_intervals = algo_params.get("wbs_n_intervals", [200])
            wbs_thr = algo_params.get("wbs_threshold", [None])
            wbs_seed = algo_params.get("random_state", [42])
            n_int = int(
                wbs_intervals[0] if isinstance(wbs_intervals, list) else wbs_intervals
            )
            thr = wbs_thr[0] if isinstance(wbs_thr, list) else wbs_thr
            seed = wbs_seed[0] if isinstance(wbs_seed, list) else wbs_seed
            bkpts = search_mod.wild_binary_segmentation(
                signal,
                n_intervals=n_int,
                n_bkps=n_bkps,
                min_size=min_size,
                threshold=None if thr is None else float(thr),
                random_state=None if seed is None else int(seed),
            )
            # n_bkps=1 already keeps WBS's maximum CUSUM gain. If a caller
            # still receives several indices, rank them by ruptures cost.
            if n_bkps == 1 and len(bkpts) > 1:
                kept = _strongest_cost_reduction(signal, cost, cost_params, bkpts)
                bkpts = [] if kept is None else [kept]
        elif method == SearchMethod.BOCPD or method == "bocpd":
            hazards = algo_params.get("bocpd_hazard", [1.0 / 100.0])
            thresholds = algo_params.get("bocpd_threshold", [0.5])
            max_runs = algo_params.get("bocpd_max_run", [None])
            hazard = float(hazards[0] if isinstance(hazards, list) else hazards)
            thr = float(thresholds[0] if isinstance(thresholds, list) else thresholds)
            max_run = max_runs[0] if isinstance(max_runs, list) else max_runs
            bkpts = search_mod.bayesian_online_changepoint_detection(
                signal,
                hazard=hazard,
                threshold=thr,
                max_run=None if max_run is None else int(max_run),
                min_size=min_size,
                strongest_only=n_bkps == 1,
            )
        elif method == SearchMethod.MOSUM or method == "mosum":
            bandwidths = algo_params.get("mosum_bandwidth", [20])
            thresholds = algo_params.get("mosum_threshold", [None])
            bw = int(bandwidths[0] if isinstance(bandwidths, list) else bandwidths)
            thr = thresholds[0] if isinstance(thresholds, list) else thresholds
            bkpts = search_mod.moving_sum_scanner(
                signal,
                bandwidth=bw,
                n_bkps=n_bkps,
                min_size=min_size,
                threshold=None if thr is None else float(thr),
            )
        elif method == SearchMethod.KCP or method == "kcp":
            kernel_name = "rbf" if cost == "rbf" else "linear"
            algo = rpt.KernelCPD(
                kernel=kernel_name, params=cost_params, min_size=min_size
            )
            bkpts = algo.fit_predict(signal, n_bkps=n_bkps)
        elif method == SearchMethod.DYNP or method == "dynp":
            algo = rpt.Dynp(model=cost, params=cost_params, min_size=min_size, jump=5)
            bkpts = algo.fit_predict(signal, n_bkps=n_bkps)
        else:
            algo = rpt.Pelt(model=cost, params=cost_params, min_size=min_size)
            pen = float(np.log(max(n, 2)) * np.std(signal) ** 2)
            bkpts = algo.fit_predict(signal, pen=pen)
            if n_bkps == 1:
                kept = _strongest_cost_reduction(signal, cost, cost_params, bkpts)
                bkpts = [] if kept is None else [kept]
    except Exception:
        logger.exception("%s failed; falling back to Dynp single break", method)
        try:
            algo = rpt.Dynp(model=cost, params=cost_params, min_size=min_size, jump=5)
            bkpts = algo.fit_predict(signal, n_bkps=1)
        except Exception:
            return []
    return [int(b) for b in bkpts if 0 < int(b) < n - 1]


def _significance_level(test: dict) -> float:
    """Scalar alpha from a combo dict, or the first entry of a list."""
    raw = test.get("significance_level", 0.05)
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else 0.05
    if raw is None:
        return 0.05
    return float(raw)


def _apply_bh(
    valid: list[int],
    invalid: list[int],
    tested: dict[int, float],
    test: dict,
) -> tuple[list[int], list[int]]:
    """Drop accepted breakpoints that fail Benjamini–Hochberg.

    The family is every tested candidate. Rejected indices are appended to
    ``invalid``. Accepted indices that survive stay in ``valid``; the search
    does not promote a candidate it did not already select.
    """
    if not tested:
        return valid, invalid
    ordered = sorted(tested)
    decision = fdr_control_breakpoints(
        ordered,
        [tested[index] for index in ordered],
        alpha=_significance_level(test),
    )
    rejected = set(decision["rejected"])
    kept_valid = [index for index in valid if index not in rejected]
    return kept_valid, [*invalid, *rejected]


def _search_and_test_frames(
    mapped_dfs: list[pl.DataFrame],
    fallback: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Search on every mapping concatenated; test on the first.

    Column-wise concatenation makes an ℓ2 ruptures cost the sum of the
    per-mapping costs, so the chosen split minimises their average. The
    two-sample test stays on mapping 0. A single mapping is that frame.
    """
    if not mapped_dfs:
        return fallback, fallback
    if len(mapped_dfs) == 1:
        return mapped_dfs[0], mapped_dfs[0]
    n = min(frame.height for frame in mapped_dfs)
    pieces: list[pl.DataFrame] = []
    for index, frame in enumerate(mapped_dfs):
        sliced = frames.slice_rows(frame, 0, n)
        cols = frames.feature_columns(sliced)
        renamed = {col: f"m{index}__{col}" for col in cols}
        pieces.append(sliced.select(cols).rename(renamed))
    features = pl.concat(pieces, how="horizontal")
    head = frames.slice_rows(mapped_dfs[0], 0, n)
    if frames.DATE_COL in head.columns:
        search = pl.concat([head.select(frames.DATE_COL), features], how="horizontal")
    else:
        search = features
    return search, head


_SELECTION_MAX_BIAS = 0.3  # variance bias allowed in the replicate block null


def _selection_null_pvalue(
    stat_obs: float,
    *,
    search_segment: pl.DataFrame,
    test_segment: pl.DataFrame,
    local_bkpt: int,
    test_params: dict,
    search_method: str,
    algo_params: dict,
) -> tuple[float, float]:
    """Max-statistic p-value for the split the search chose, and replicate seconds.

    Each replicate permutes the rows of the whole segment (``test.permutation``
    scheme; an ``auto`` block length is the bias-bounded length of the observed
    segment, see ``_bias_bounded_block_length``), re-runs the
    one-break search on the permuted search frame, and computes the test
    statistic at that replicate's own best split with the same lag, window and
    sample rules. The p-value is ``(1 + #{S_rep >= S_obs}) / (N + 1)``.
    Replicate searches use the l2 (``linear``) cost even when the observed
    search uses RBF, to keep them cheap. An observed split at least
    ``window + lag`` rows from both edges is compared only with replicate
    splits that far from the edges (``min_size`` 10 otherwise).
    """
    st = bkpt_stat_tests
    perm = st._permutation_setting(test_params)
    sig = float(test_params.get("significance_level", 0.05) or 0.05)
    n_rep = st._resolve_n_permutations(
        test_params["choice"], sig, st._configured_n_permutations(test_params)
    )
    search_np = frames.to_numpy(search_segment)
    n = search_np.shape[0]
    block = st._normalise_scheme(perm["scheme"]) is st.PermutationScheme.BLOCK
    length = 1
    if block:
        pooled = frames.to_numpy(test_segment)
        setting = perm["block_length"]
        auto = isinstance(setting, str) and setting.strip().lower() in {"", "auto"}
        length = (
            st._bias_bounded_block_length(pooled, local_bkpt, _SELECTION_MAX_BIAS)
            if auto
            else st._resolve_block_length(pooled, setting, local_bkpt)
        )
    # A split nearer an edge than the test window gets clipped samples and an
    # inflated statistic. Compare a full-window observed split only with
    # full-window replicate splits; a clipped one keeps the edge-eligible null.
    lag = int(test_params.get("lag", {}).get("lag", 0) or 0)
    window = int(test_params.get("window", {}).get("window", 40) or 40)
    full = window + lag
    min_size = full if min(local_bkpt, n - local_bkpt) >= full else 10
    rng = np.random.default_rng(0)
    index = np.arange(n).reshape(-1, 1)
    count, t0 = 0, time.perf_counter()
    for _ in range(n_rep):
        order = (
            st._circular_block_permute(index, length, rng).ravel()
            if block
            else rng.permutation(n)
        )
        cand = candidate_breakpoints(
            search_np[order],
            {"kernel": str(KernelName.LINEAR)},
            search_method=search_method,
            min_size=min_size,
            algo_params=algo_params,
            n_bkps=1,
        )
        if not cand:
            continue
        permuted = test_segment[order]
        s_rep, _, _ = st.test_breakpoint(
            permuted, int(cand[0]), test_params, mapped_df=permuted, statistic_only=True
        )
        count += s_rep >= stat_obs
    return (1 + count) / (n_rep + 1), time.perf_counter() - t0


def find_and_test_bkpts(
    df: pl.DataFrame,
    mapped_dfs: list[pl.DataFrame],
    case_params: dict,
    dates: list[str],
    *,
    mapped_df_diffs: list[pl.DataFrame] | None = None,
    df_pca: pl.DataFrame | None = None,
) -> SegmentResults:
    """Recursive change-point search with statistical accept/reject.

    Every frame in ``mapped_dfs`` is concatenated column-wise for the
    ruptures search. The accept/reject test uses the first mapping only.
    When ``algo.max_breaks`` is set, the frontier search accepts at most
    that many breaks, taking the lowest p-value and then the highest
    statistic. An empty list leaves the recursion uncapped. ``algo.regimes``
    does not cap the search.
    """
    depth = int(case_params["algo"].get("depth", 1))
    search_method = case_params["algo"].get("search_method", SearchMethod.DYNP)
    if isinstance(search_method, list):
        search_method = search_method[0] if search_method else SearchMethod.DYNP
    kernel_params = _ruptures_kernel_spec(case_params.get("algo", {}))

    search, mapped = _search_and_test_frames(mapped_dfs, df)
    n = min(df.height, mapped.height, search.height)
    df = frames.slice_rows(df, 0, n)
    mapped = frames.slice_rows(mapped, 0, n)
    search = frames.slice_rows(search, 0, n)
    # ``mmd_ts`` is the only test that reads the first-difference map. The
    # frame is one row shorter (the leading null difference is dropped) and
    # shares the level frame's row coordinates.
    diff_source = None
    if case_params["test"].get("choice") == StatTest.MMD_TS and mapped_df_diffs:
        diff_source = mapped_df_diffs[0]

    valid: list[int] = []
    invalid: list[int] = []
    stats: dict[int, tuple] = {}
    hierarchy: dict[int, int] = {}
    tested: dict[int, float] = {}
    null_seconds = [0.0]
    use_search_null = (
        bkpt_stat_tests._selection_null_mode(case_params["test"]) == "search"
    )
    if use_search_null and case_params["test"].get("choice") == StatTest.MMD_TS:
        logger.warning("selection_null=search does not support mmd_ts; using none")
        use_search_null = False

    max_candidates = 40
    recursive_n_bkps = case_params.get("algo", {}).get("recursive_n_bkps")
    if recursive_n_bkps is not None:
        recursive_n_bkps = int(
            recursive_n_bkps[0]
            if isinstance(recursive_n_bkps, list)
            else recursive_n_bkps
        )
    else:
        # Recursive splits need one strong candidate per segment, not full PELT lists.
        recursive_n_bkps = 1

    # BH's rank-1 line is alpha/M. Raise an unset permutation count so a
    # fully separated break is not lost to the 1/(N+1) floor. ``none`` and
    # an explicit count are unchanged.
    bkpt_stat_tests._raise_unset_permutations_for_bh(
        case_params["test"],
        depth=depth,
        n_bkps=recursive_n_bkps,
    )

    def _evaluate_segment(
        start: int, end: int, level: int
    ) -> tuple[int, float, float] | None:
        """Test candidates on ``[start, end)`` and return the best accept.

        The best accept is the lowest p-value, then the highest statistic.
        Rejects are recorded. The winner is not added to ``valid`` here.
        """
        if level > depth or end - start < 30:
            return None
        test_segment = frames.slice_rows(mapped, start, end)
        search_segment = frames.slice_rows(search, start, end)
        # γ is the heuristic on the concatenated search slice, not on the reduced frame.
        resolved_kernel = _resolve_ruptures_gamma(search_segment, kernel_params)
        local = candidate_breakpoints(
            frames.to_numpy(search_segment),
            resolved_kernel,
            search_method=search_method,
            min_size=10,
            algo_params=case_params.get("algo", {}),
            n_bkps=recursive_n_bkps,
        )
        if not local:
            return None

        # Full-series PELT can still return many candidates; subsample when needed.
        if recursive_n_bkps != 1 and len(local) > max_candidates:
            idx = np.linspace(0, len(local) - 1, max_candidates, dtype=int)
            local = [local[i] for i in idx]

        best_bkpt: int | None = None
        best_pval = 1.0
        best_stat = -np.inf

        for loc in local:
            bkpt = start + loc
            if bkpt <= start + 5 or bkpt >= end - 5:
                continue
            date = dates[bkpt] if bkpt < len(dates) else str(bkpt)
            test_params = dict(case_params["test"])
            try:
                hyp = hyperparameter_selection.select_hyperparameters(
                    {"test": test_params, "algo": case_params.get("algo", {})},
                    date,
                    df=df_pca if df_pca is not None else df,
                    bkpt=bkpt,
                )
                if hyp.lag:
                    test_params["lag"] = hyp.lag
                if hyp.window:
                    test_params["window"] = hyp.window
                if hyp.sample_size:
                    test_params["sample_size"] = hyp.sample_size
            except Exception:
                logger.exception(
                    "Hyperparameter selection failed at %s; using defaults", date
                )

            try:
                call_kwargs: dict = {"mapped_df": test_segment}
                if diff_source is not None:
                    diff_segment = frames.slice_rows(diff_source, start, end)
                    if diff_segment.height:
                        call_kwargs["mapped_df_diff"] = diff_segment
                stat, pval, accept = bkpt_stat_tests.test_breakpoint(
                    frames.slice_rows(df, start, end),
                    bkpt - start,
                    test_params,
                    **call_kwargs,
                )
                if use_search_null:
                    pval, secs = _selection_null_pvalue(
                        stat,
                        search_segment=search_segment,
                        test_segment=test_segment,
                        local_bkpt=bkpt - start,
                        test_params=test_params,
                        search_method=search_method,
                        algo_params=case_params.get("algo", {}),
                    )
                    null_seconds[0] += secs
                    accept = pval < float(test_params.get("significance_level", 0.05))
            except Exception:
                logger.exception("Stat test failed at %s", date)
                invalid.append(bkpt)
                stats[bkpt] = (0.0, 1.0)
                tested[bkpt] = 1.0
                hierarchy[bkpt] = level
                continue

            stats[bkpt] = (stat, pval)
            tested[bkpt] = float(pval)
            hierarchy[bkpt] = level
            if accept and (
                pval < best_pval or (pval == best_pval and stat > best_stat)
            ):
                best_pval = pval
                best_stat = stat
                best_bkpt = bkpt
            elif not accept:
                invalid.append(bkpt)

        if best_bkpt is None:
            return None
        return best_bkpt, best_pval, best_stat

    def recurse(start: int, end: int, level: int) -> None:
        found = _evaluate_segment(start, end, level)
        if found is None:
            return
        bkpt, _pval, _stat = found
        valid.append(bkpt)
        recurse(start, bkpt, level + 1)
        recurse(bkpt, end, level + 1)

    def _search_capped(max_breaks: int) -> None:
        """Accept up to ``max_breaks`` splits, lowest p-value then highest statistic.

        The frontier holds the best accept of each open segment. Each step
        takes the best of those and only then scores its two sides. Once
        the cap is full the remaining frontier splits are rejected and
        their children are not searched.
        """
        if max_breaks <= 0:
            return
        # (p-value, negative statistic, breakpoint, start, end, level)
        frontier: list[tuple[float, float, int, int, int, int]] = []
        seed = _evaluate_segment(0, n, 1)
        if seed is None:
            return
        bkpt, pval, stat = seed
        frontier.append((pval, -stat, bkpt, 0, n, 1))
        while frontier and len(valid) < max_breaks:
            frontier.sort()
            pval, _neg_stat, bkpt, start, end, level = frontier.pop(0)
            valid.append(bkpt)
            if len(valid) >= max_breaks:
                for leftover in frontier:
                    invalid.append(leftover[2])
                break
            for child_start, child_end in ((start, bkpt), (bkpt, end)):
                child = _evaluate_segment(child_start, child_end, level + 1)
                if child is None:
                    continue
                child_bkpt, child_pval, child_stat = child
                frontier.append(
                    (
                        child_pval,
                        -child_stat,
                        child_bkpt,
                        child_start,
                        child_end,
                        level + 1,
                    )
                )

    def _log_null_time() -> None:
        if use_search_null:
            logger.info("selection_null=search replicates took %.2fs", null_seconds[0])

    break_cap = _accepted_break_cap(case_params.get("algo", {}))
    if break_cap is None:
        recurse(0, n, 1)
    else:
        _search_capped(break_cap)
    _log_null_time()
    if bkpt_stat_tests._multiple_testing_mode(case_params["test"]) == "bh":
        valid, invalid = _apply_bh(valid, invalid, tested, case_params["test"])
    valid = sorted(set(valid))
    invalid = sorted(set(invalid) - set(valid))
    labels = utils.convert_bkpts_to_labels(valid, n)
    return SegmentResults(
        bkpts=valid,
        invalid_bkpts=invalid,
        stats=stats,
        hierarchy={b: hierarchy.get(b, 1) for b in valid + invalid},
        labels=labels,
        params=case_params,
    )
