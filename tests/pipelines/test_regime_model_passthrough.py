"""``regime_model`` survives Graph 1 post-processing and is dropped by Graph 2."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from gulfstream.api import detect_regimes, refine_regimes
from gulfstream.common.config import load_config
from gulfstream.common.results import SegmentResults

_CONFIG = Path("config/graph1/classical_ms_var.yaml")
N = 300


def _frame() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 1.0, size=(N, 3))
    values[N // 2 :] += 2.0
    start = date(2020, 1, 1)
    return pl.DataFrame(
        {
            "date": pl.date_range(start, start + timedelta(days=N - 1), eager=True),
            "f0": values[:, 0],
            "f1": values[:, 1],
            "f2": values[:, 2],
        }
    )


def _params(tmp_path: Path, export: bool) -> dict:
    params = load_config(
        _CONFIG, img_dir=str(tmp_path / "img"), log_dir=str(tmp_path / "log")
    ).to_params()
    params["algo"]["ms_var_export_model"] = export
    params["metrics"].update(mode="off", plot=False)
    return params


@pytest.mark.slow
def test_detect_regimes_returns_exported_model(tmp_path: Path) -> None:
    result = detect_regimes(_frame(), _params(tmp_path, export=True))
    assert result is not None and result.regime_model is not None
    model = result.regime_model
    assert model["method"] == "ms_var_hamilton"
    assert model["fallback"] is False
    np.testing.assert_allclose(np.sum(model["transitions"], axis=1), 1.0, atol=1e-12)
    assert set(model["state_ids"]) == set(result.state_labels)


@pytest.mark.slow
def test_detect_regimes_flag_off_has_no_model(tmp_path: Path) -> None:
    result = detect_regimes(_frame(), _params(tmp_path, export=False))
    assert result is not None and result.regime_model is None


@pytest.mark.slow
def test_refine_regimes_drops_exported_model(tmp_path: Path) -> None:
    df = _frame()
    seed = detect_regimes(df, _params(tmp_path, export=True))
    assert seed is not None and seed.regime_model is not None
    cfg = {
        "metrics": {"mode": "off", "plot": False, "dir": str(tmp_path / "m")},
        "log": {"dir": str(tmp_path / "logs"), "level": "WARNING"},
        "retrain": {"interactive": False, "features": ["__auto__"], "max_iter": 0},
    }
    refined = refine_regimes(df, cfg, seed=seed)
    assert isinstance(refined, SegmentResults)
    assert refined.regime_model is None
