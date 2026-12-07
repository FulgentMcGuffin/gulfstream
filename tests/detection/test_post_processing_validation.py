"""``entropy`` and ``neighbor_comparison`` fail in ``coerce_params``."""

import pytest

from gulfstream.common.config import Config, coerce_params


@pytest.mark.parametrize("method", ["entropy", "neighbor_comparison"])
def test_coerce_params_rejects_unimplemented_post_processing(method: str) -> None:
    with pytest.raises(ValueError, match="unimplemented method"):
        coerce_params({"algo": {"post_processing_method": [method]}})


def test_config_object_rejects_entropy() -> None:
    cfg = Config.model_validate({"algo": {"post_processing_method": "entropy"}})
    with pytest.raises(ValueError, match="entropy"):
        coerce_params(cfg)


def test_supported_methods_still_validate() -> None:
    for method in ("majority_voting", "nopost_processing"):
        params = coerce_params({"algo": {"post_processing_method": [method]}})
        assert params["algo"]["post_processing_method"] == [method]
