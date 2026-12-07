"""Nelson–Siegel λ defaults to the per-year Diebold–Li value."""
from pathlib import Path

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
