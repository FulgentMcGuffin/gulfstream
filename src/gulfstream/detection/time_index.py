"""Breakpoint index / date conversions and regime interval helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from gulfstream.common import frames
from gulfstream.common.results import AlgoResults, SegmentResults


def get_strs_from_df_index(df: pl.DataFrame) -> list[str]:
    """Return string labels for each row date."""
    return frames.date_strs(df)


def _get_dates_from_df_index(df_slice: pl.DataFrame) -> list:
    """Return plottable x-coordinates from a dataframe date column."""
    if df_slice.height == 0:
        return []
    return frames.dates_series(df_slice).to_list()


def _get_date_labels_for_plots(
    df: pl.DataFrame,
    bkpts: list[int],
    newlines: bool = False,
) -> list[str]:
    """Human-readable regime date labels for legends."""
    dates = get_strs_from_df_index(df)
    n = len(dates)
    edges = [0] + sorted(b for b in bkpts if 0 < b < n) + [n]
    sep = "\n" if newlines else " → "
    labels = []
    for i in range(len(edges) - 1):
        start = dates[edges[i]] if edges[i] < n else dates[-1]
        end_idx = edges[i + 1] - 1
        end = dates[end_idx] if 0 <= end_idx < n else dates[-1]
        labels.append(f"{start}{sep}{end}")
    return labels


def get_regime_intervals(bkpt_hierarchy: dict, index) -> pl.DataFrame:
    """Build Start/End/Regime dataframe from breakpoint hierarchy keys."""
    n = len(index)
    bkpts = sorted(int(b) for b in bkpt_hierarchy.keys() if 0 < int(b) < n)
    edges = [0] + bkpts + [n]
    rows = []
    for i in range(len(edges) - 1):
        start_i, end_i = edges[i], edges[i + 1]
        if end_i <= start_i:
            continue
        rows.append(
            {
                "Start": index[start_i],
                "End": index[min(end_i - 1, n - 1)],
                "Regime": i,
            }
        )
    return (
        pl.DataFrame(rows)
        if rows
        else pl.DataFrame(
            schema={"Start": pl.Object, "End": pl.Object, "Regime": pl.Int64}
        )
    )


def get_regime_intervals_from_labels(labels: list[int], index) -> pl.DataFrame:
    """Build intervals from a contiguous label sequence."""
    if not labels:
        return pl.DataFrame(
            schema={"Start": pl.Object, "End": pl.Object, "Regime": pl.Int64}
        )
    rows = []
    start = 0
    current = labels[0]
    for i in range(1, len(labels)):
        if labels[i] != current:
            rows.append({"Start": index[start], "End": index[i - 1], "Regime": current})
            start = i
            current = labels[i]
    rows.append(
        {"Start": index[start], "End": index[len(labels) - 1], "Regime": current}
    )
    return pl.DataFrame(rows)


# Back-compat alias
get_regime_intervals_legacy = get_regime_intervals_from_labels


def _aligned_state_labels(labels: list[int] | None, length: int) -> list[int] | None:
    """Copy a per-row state sequence when it indexes ``length`` rows.

    A shorter sequence (DMD window units) is left unset. Remapping those
    indices is a separate item.
    """
    if labels is None or len(labels) != length:
        return None
    return [int(x) for x in labels]


def _is_dmd_params(params: dict | None) -> bool:
    """True when breakpoints are still in DMD window units."""
    if not isinstance(params, dict):
        return False
    algo = params.get("algo")
    return isinstance(algo, dict) and str(algo.get("dimred")) == "dmd"


def _to_original_index(bkpt: int, params: dict | None) -> int:
    """Map one breakpoint when ``params`` record a DMD reduction.

    Other reductions, and results with no ``algo`` dict, stay on the index
    they already use. ``convert_dimred_index_to_original_index`` is the DMD
    formula (``bkpt * stride + window // 2``).
    """
    if not _is_dmd_params(params):
        return int(bkpt)
    assert isinstance(params, dict)
    return convert_dimred_index_to_original_index(int(bkpt), params)


def convert_results(
    res: SegmentResults | AlgoResults,
    length: int,
) -> SegmentResults | AlgoResults:
    """Clamp breakpoints onto ``length`` rows.

    When ``params["algo"]["dimred"]`` is ``dmd``, every breakpoint is mapped
    with ``convert_dimred_index_to_original_index`` before that clamp. The
    same map is applied to invalid breakpoints and to ``stats`` and
    ``hierarchy`` keys. Labels are then built from the surviving breakpoints.

    Hard-label ``AlgoResults`` keep the detector's own state ids on
    ``state_labels`` and replace ``labels`` with contiguous run ids.
    A label sequence whose length is not ``length`` is not attached.
    DMD window-unit state labels stay unset.
    """

    def _mapped(bkpt: int) -> int:
        return _to_original_index(bkpt, res.params)

    def _clamp(bkpts: list[int]) -> list[int]:
        return [b for b in (_mapped(b) for b in bkpts) if 0 < b < length - 1]

    if isinstance(res, SegmentResults):
        new_bkpts = _clamp(list(res.bkpts))
        new_invalid = _clamp(list(res.invalid_bkpts))
        mapped_stats = {_mapped(b): value for b, value in res.stats.items()}
        mapped_hier = {_mapped(b): value for b, value in res.hierarchy.items()}
        new_stats = {b: mapped_stats[b] for b in new_bkpts if b in mapped_stats}
        new_hier = {b: mapped_hier[b] for b in new_bkpts if b in mapped_hier}
        labels = res.labels
        # DMD labels index window rows. Rebuild them from the mapped breakpoints
        # even when that window count happens to equal ``length``.
        if labels is None or len(labels) != length or _is_dmd_params(res.params):
            labels = bkpts_to_labels(new_bkpts, length)
        return SegmentResults(
            bkpts=new_bkpts,
            invalid_bkpts=new_invalid,
            stats=new_stats,
            hierarchy=new_hier,
            labels=labels,
            params=res.params,
            state_labels=_aligned_state_labels(res.state_labels, length),
            regime_model=res.regime_model,
        )
    new_bkpts = _clamp(list(res.bkpts))
    carried = res.state_labels if res.state_labels is not None else res.labels
    return AlgoResults(
        bkpts=new_bkpts,
        labels=bkpts_to_labels(new_bkpts, length),
        params=res.params,
        state_labels=_aligned_state_labels(carried, length),
        regime_model=res.regime_model,
    )


def _shift_algo_results(res: SegmentResults, start: int) -> SegmentResults:
    """Add start offset to all breakpoint indices (targeted retrain)."""

    def shift_list(xs: list[int]) -> list[int]:
        return [x + start for x in xs]

    return SegmentResults(
        bkpts=shift_list(res.bkpts),
        invalid_bkpts=shift_list(res.invalid_bkpts),
        stats={k + start: v for k, v in res.stats.items()},
        hierarchy={k + start: v for k, v in res.hierarchy.items()},
        labels=res.labels,
        params=res.params,
        state_labels=list(res.state_labels) if res.state_labels is not None else None,
    )


def convert_dimred_index_to_original_index(bkpt: int, params: dict) -> int:
    """Map a dimred-index breakpoint to original series index (identity for PCA)."""
    algo = params.get("algo", {})
    if algo.get("dimred") == "dmd":
        stride = int(algo.get("dmd_stride", 1) or 1)
        window = int(algo.get("dmd_rolling_window", 1) or 1)
        return int(bkpt * stride + window // 2)
    return int(bkpt)


def convert_original_index_to_dimred_index(idx: int, params: dict) -> int:
    """Map an original-series index to dimred units (identity for PCA)."""
    algo = params.get("algo", {})
    if algo.get("dimred") == "dmd":
        stride = int(algo.get("dmd_stride", 1) or 1)
        window = int(algo.get("dmd_rolling_window", 1) or 1)
        return max(0, int((idx - window // 2) // stride))
    return int(idx)


def bkpts_to_labels(bkpts: list[int], length: int) -> list[int]:
    labels = np.zeros(length, dtype=int)
    edges = [0] + sorted(b for b in bkpts if 0 < b < length) + [length]
    for i in range(len(edges) - 1):
        labels[edges[i] : edges[i + 1]] = i
    return labels.tolist()


REGIMES_STAT_COLUMN = "Stat"
REGIMES_P_VALUE_COLUMN = "P Value"


def stat_pair(value: object) -> tuple[float, float] | None:
    """First two entries of a ``(statistic, p-value)`` record, or ``None``."""
    if not isinstance(value, tuple | list) or len(value) < 2:
        return None
    return float(value[0]), float(value[1])


def _row_stat_pair(row: dict, loc: int) -> tuple[float, float] | None:
    """Read ``Stat`` / ``P Value``. Both null means the row has no statistic."""
    stat = row.get(REGIMES_STAT_COLUMN)
    pval = row.get(REGIMES_P_VALUE_COLUMN)
    if stat is None and pval is None:
        return None
    try:
        return float(stat), float(pval)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"regimes_df {REGIMES_STAT_COLUMN} / {REGIMES_P_VALUE_COLUMN} "
            f"at row index {loc} are not numeric."
        ) from exc


def regimes_df_to_bkpts(
    df: pl.DataFrame,
    regimes_df: pl.DataFrame | None,
    default_stat: tuple[float, float] | None = None,
) -> tuple[list[int], dict[int, int], dict[int, tuple[float, float]]]:
    """Convert a seed regimes_df into breakpoints, hierarchy, and statistics.

    Empty / None regimes_df → no breakpoints.
    Uses ``End`` of all but the last row as breakpoint dates.

    ``Stat`` and ``P Value``, when both columns are present, become
    ``bkpt_stats``. A row that leaves both empty has no statistic. ``default_stat``
    fills only those gaps (and every breakpoint when the columns are absent).
    """
    empty = (
        regimes_df is None
        or not isinstance(regimes_df, pl.DataFrame)
        or regimes_df.height == 0
        or regimes_df.height < 2
    )
    if empty:
        return [], {}, {}

    required = {"End", "Hierarchy Level of End"}
    missing = required - set(regimes_df.columns)
    if missing:
        raise KeyError(f"regimes_df missing columns: {sorted(missing)}")

    columns = set(regimes_df.columns)
    has_stats = {REGIMES_STAT_COLUMN, REGIMES_P_VALUE_COLUMN} <= columns
    bkpt_index_dict: dict[int, int] = {}
    bkpt_stats: dict[int, tuple[float, float]] = {}
    # All but the last row.
    for row in regimes_df.slice(0, regimes_df.height - 1).iter_rows(named=True):
        end_val = row["End"]
        try:
            loc = frames.row_index_for_date(df, end_val)
        except KeyError:
            continue
        if not 0 < loc < df.height:
            continue
        bkpt_index_dict[loc] = int(row["Hierarchy Level of End"])
        if has_stats:
            pair = _row_stat_pair(row, loc)
            if pair is not None:
                bkpt_stats[loc] = pair
    bkpts = sorted(bkpt_index_dict.keys())
    if default_stat is not None:
        bkpt_stats = {b: bkpt_stats.get(b, default_stat) for b in bkpts}
    return bkpts, bkpt_index_dict, bkpt_stats
