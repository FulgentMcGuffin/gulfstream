"""Shipped Graph 1 and Graph 2 configs pin ``algo.random_state``."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gulfstream.common.config import load_config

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
