"""Shipped Graph 1 and Graph 2 configs pin ``algo.random_state``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from gulfstream.common.config import load_config
from gulfstream.common.frames import from_numpy
from gulfstream.pipelines.single_pass import run_single_segmentation

_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIRS = (_ROOT / "config" / "graph1", _ROOT / "config" / "graph2")


def _algo_configs() -> list[Path]:
    found: list[Path] = []
    for folder in _CONFIG_DIRS:
        for path in sorted(folder.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            algo = raw.get("algo") if isinstance(raw, dict) else None
            if isinstance(algo, dict):
                found.append(path)
    return found


_ALGO_CONFIGS = _algo_configs()


def test_shipped_algo_scan_finds_configs() -> None:
    assert _ALGO_CONFIGS


@pytest.mark.parametrize(
    "path",
    _ALGO_CONFIGS,
    ids=[path.relative_to(_ROOT / "config").as_posix() for path in _ALGO_CONFIGS],
)
def test_shipped_algo_random_state_is_non_empty(path: Path) -> None:
    cfg = load_config(path, img_dir="outputs/img", log_dir="outputs/log")
    assert cfg.algo.random_state


def test_default_core_breakpoints_ignore_the_global_rng() -> None:
    """Six ``default_core.yaml`` passes agree after the global RNG is reseeded.

    The frame is one draw: ``default_rng(1)``, 300 rows of N(0, 1) then 300 of
    N(0.35, 1), four columns. ``algo.random_state: [42]`` keeps the RFF map off
    ``np.random.seed``.
    """
    rng = np.random.default_rng(1)
    values = np.r_[rng.normal(0, 1, (300, 4)), rng.normal(0.35, 1, (300, 4))]
    frame = from_numpy(values, columns=["f0", "f1", "f2", "f3"])
    params = load_config(
        _ROOT / "config" / "graph1" / "default_core.yaml",
        img_dir="outputs/img",
        log_dir="outputs/log",
    ).to_params()
    found: list[list[int]] = []
    for k in range(6):
        np.random.seed(7 * k + 1)
        found.append(list(run_single_segmentation(frame, params).bkpts))
    assert found == [found[0]] * 6
