"""Nelson–Siegel λ defaults to the per-year Diebold–Li value."""

from pathlib import Path

import numpy as np
import polars as pl
import yaml

from gulfstream.dimred.classical.nelson_siegel import (
    _nelson_siegel_dimred,
    _nelson_siegel_generator,
)

_ROOT = Path(__file__).resolve().parents[2]
_YEARLY = 0.7308


def _three_tenor_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [1, 2],
            "2Y": [1.0, 1.1],
            "5Y": [1.5, 1.6],
            "10Y": [2.0, 2.1],
        }
    )


def test_default_lambda_is_yearly_diebold_li():
    result = _nelson_siegel_dimred(_three_tenor_frame())
    assert result.ns_lambda == _YEARLY


def test_omitted_and_empty_grid_use_yearly_default():
    df = _three_tenor_frame()
    omitted = list(
        _nelson_siegel_generator(df, {"algo": {"dimred": ["nelson_siegel"]}})
    )
    empty = list(
        _nelson_siegel_generator(
            df, {"algo": {"dimred": ["nelson_siegel"], "ns_lambda": []}}
        )
    )
    assert [row.ns_lambda for row in omitted] == [_YEARLY]
    assert [row.ns_lambda for row in empty] == [_YEARLY]


def test_shipped_graph1_config_uses_yearly_lambda():
    path = _ROOT / "config" / "graph1" / "graph1_nelson_siegel_dimred.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["algo"]["ns_lambda"] == [_YEARLY]


# Manual §5.2 / Figure 5.6. Tenors are 3 months to 30 years. Curvature's
# long-run mean is not stated there, so it is 0; the fitted level is about 4.
# Factor innovation scale is not stated; 0.1 keeps the AR(1) persistent.
_TENOR_COLUMNS = (
    "0.25Y",
    "0.5Y",
    "1Y",
    "2Y",
    "3Y",
    "5Y",
    "7Y",
    "10Y",
    "20Y",
    "30Y",
)
_N_DAYS = 1000
_SLOPE_STEP = 600
_PHI = 0.98
_FACTOR_SD = 0.1
_MEAS_SD = 0.03
_MONTHLY_LAMBDA = 0.0609


def _ar1(mean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """AR(1) pulled toward a possibly time-varying long-run mean."""
    out = np.empty(mean.shape[0])
    out[0] = mean[0]
    shocks = rng.normal(0.0, _FACTOR_SD, mean.shape[0])
    for t in range(1, mean.shape[0]):
        out[t] = mean[t] + _PHI * (out[t - 1] - mean[t - 1]) + shocks[t]
    return out


def _ns_curve(tau: np.ndarray, betas: np.ndarray, lam: float) -> np.ndarray:
    """Nelson–Siegel yields at one λ. ``betas`` is (n, 3)."""
    scaled = lam * tau
    slope = (1.0 - np.exp(-scaled)) / scaled
    curve = slope - np.exp(-scaled)
    loadings = np.column_stack([np.ones_like(tau), slope, curve])
    return betas @ loadings.T


def _figure_5_6_curve() -> pl.DataFrame:
    """1,000-day curve whose slope mean steps from -1.5 to 0.6 at row 600."""
    rng = np.random.default_rng(0)
    tau = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30], dtype=float)
    level = np.full(_N_DAYS, 4.0)
    slope = np.full(_N_DAYS, -1.5)
    slope[_SLOPE_STEP:] = 0.6
    betas = np.column_stack(
        [
            _ar1(level, rng),
            _ar1(slope, rng),
            _ar1(np.zeros(_N_DAYS), rng),
        ]
    )
    yields = _ns_curve(tau, betas, _YEARLY)
    yields += rng.normal(0.0, _MEAS_SD, yields.shape)
    data: dict[str, list[float] | list[int]] = {"date": list(range(_N_DAYS))}
    for name, column in zip(_TENOR_COLUMNS, yields.T, strict=True):
        data[name] = column.tolist()
    return pl.DataFrame(data)


def _level_slope_corr(result) -> float:
    betas = result.df.select("c0", "c1").to_numpy()
    return float(np.corrcoef(betas[:, 0], betas[:, 1])[0, 1])


def test_default_lambda_on_figure_5_6_slope_step():
    df = _figure_5_6_curve()
    fitted = _nelson_siegel_dimred(df)
    monthly = _nelson_siegel_dimred(df, ns_lambda=_MONTHLY_LAMBDA)

    assert fitted.ns_lambda == _YEARLY
    corr = _level_slope_corr(fitted)
    monthly_corr = _level_slope_corr(monthly)
    assert corr > -0.9
    assert monthly_corr < -0.95

    maturities = np.asarray(fitted.model["maturities"], dtype=float)
    loadings = np.asarray(fitted.model["loadings"])
    peak = float(maturities[int(np.argmax(loadings[:, 2]))])
    assert maturities.tolist() == [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30]
    assert 1.5 <= peak <= 4.0
