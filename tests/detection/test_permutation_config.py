"""``test.permutation`` is a validated config field and a test-combo key."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gulfstream.common.config import Config
from gulfstream.common.options import PermutationScheme
from gulfstream.detection.stat_tests import test_param_combos as param_combos
from gulfstream.workflow.defaults import default_graph1_params


def test_permutation_defaults_to_iid_and_auto() -> None:
    cfg = Config.model_validate({})
    assert cfg.test.permutation.scheme == PermutationScheme.IID
    assert cfg.test.permutation.block_length == "auto"
    dumped = cfg.to_params()["test"]["permutation"]
    assert dumped == {"scheme": "iid", "block_length": "auto", "on_few_blocks": "warn"}
    assert default_graph1_params()["test"]["permutation"] == dumped


def test_permutation_accepts_block_and_numeric_strings() -> None:
    cfg = Config.model_validate(
        {"test": {"permutation": {"scheme": " BLOCK ", "block_length": "12"}}}
    )
    assert cfg.test.permutation.scheme == PermutationScheme.BLOCK
    assert cfg.test.permutation.block_length == 12


@pytest.mark.parametrize(
    "permutation",
    [
        {"scheme": "circular"},
        {"block_length": 0},
        {"block_length": -3},
        {"block_length": "none"},
        {"block_length": True},
    ],
)
def test_permutation_rejects_invalid_values(permutation: dict) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"test": {"permutation": permutation}})


def test_param_combos_carry_permutation_on_every_combo() -> None:
    params = {
        "test": {
            "choice": ["mmd_no_ts", "energy_distance"],
            "lag": [{}],
            "window": [{}],
            "sample_size": [{}],
            "significance_level": [0.05, 0.01],
            "permutation": {"scheme": "block", "block_length": "auto"},
        }
    }
    combos = list(param_combos(params))
    assert len(combos) == 4
    assert all(
        combo["permutation"]
        == {"scheme": "block", "block_length": "auto", "on_few_blocks": "warn"}
        for combo in combos
    )


def test_param_combos_default_permutation_when_omitted() -> None:
    combos = list(
        param_combos(
            {
                "test": {
                    "choice": ["mmd_no_ts"],
                    "significance_level": [0.05],
                }
            }
        )
    )
    assert len(combos) == 1
    assert combos[0]["permutation"] == {
        "scheme": "iid",
        "block_length": "auto",
        "on_few_blocks": "warn",
    }
