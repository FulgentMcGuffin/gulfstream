from __future__ import annotations

"""
Regime detection using hidden Markov models.
Currently just Gaussian HMM, but could add others.
"""
import logging

import hmmlearn.hmm as hmm
import numpy as np
import polars as pl

from gulfstream.common import frames, utils
from gulfstream.common.results import AlgoResults
from gulfstream.detectors import common_validation as common

logger = logging.getLogger(__name__)


def _hmm_start_seed(random_state: int | None, start: int, n_init: int) -> int | None:
    """Seed for restart ``start``.

    One omitted seed (``n_init`` 1) stays unseeded, matching a single
    ``GaussianHMM`` fit. Otherwise restart ``i`` uses ``random_state + i``,
    with an omitted seed treated as 0.
    """
    if random_state is None and n_init == 1:
        return None
    base = 0 if random_state is None else int(random_state)
    return base + start


def fit_best_gaussian_hmm(
    X: np.ndarray,
    *,
    n_components: int,
    n_iter: int = 100,
    random_state: int | None = None,
    n_init: int = 1,
    covariance_type: str = "full",
    min_covar: float = 1e-2,
):
    """Fit ``n_init`` Gaussian HMMs and return the one with the highest score.

    Restart ``i`` uses seed ``random_state + i``. Ties keep the earlier restart.
    """
    starts = int(n_init)
    if starts < 1:
        raise ValueError(f"hmm_n_init must be a positive int. Got {n_init}.")
    best = None
    best_score = -np.inf
    for i in range(starts):
        model = hmm.GaussianHMM(
            n_components=n_components,
            n_iter=n_iter,
            covariance_type=covariance_type,
            min_covar=min_covar,
            random_state=_hmm_start_seed(random_state, i, starts),
        )
        model.fit(X)
        score = float(model.score(X))
        if best is None or score > best_score:
            best = model
            best_score = score
    return best


def gaussian_hmm_predict_regimes(
    df: pl.DataFrame,
    regimes: int,
    hmm_n_iter: int = 100,
    hmm_n_init: int = 1,
    random_state: int | None = None,
    **kwargs,
) -> AlgoResults:
    """
    Find regimes using an HMM with Gaussian emissions.

    Parameters
    ----------
    regimes : int
        Number of hidden states. Also equal to the number of regimes.
    hmm_n_init : int
        Random restarts. The highest ``score()`` is kept. Default 1 is one fit.
    random_state : int or None
        Base seed. Restart ``i`` uses ``random_state + i``.

    Returns
    -------
    AlgoResults
        Container containing the breakpoints and labels (params attribute is None).
    """
    X = frames.to_numpy(df)
    model = fit_best_gaussian_hmm(
        X,
        n_components=regimes,
        n_iter=hmm_n_iter,
        random_state=random_state,
        n_init=hmm_n_init,
    )
    hidden_states = model.predict(X)
    labels = utils._map_labels_to_ordered_integers(hidden_states)
    bkpts = utils._convert_labels_to_bkpts(labels)
    return AlgoResults(bkpts=bkpts, labels=labels)


def hmm_predict_regimes(df: pl.DataFrame, hmm_emissions: str, **kwargs) -> AlgoResults:
    """
    Find regimes using HMMs.

    Parameters
    ----------
    kwargs : dict
        Contains the required keyword arguments for whichever HMM method to use.
    """
    hmm_dispatch = {"gaussian": gaussian_hmm_predict_regimes}
    handler = hmm_dispatch.get(hmm_emissions)
    if not handler:
        raise ValueError(f"Unknown HMM emissions {hmm_emissions}.")
    return handler(df, **kwargs)


def gaussian_hmm_param_generator(params: dict):
    """
    Yield all valid combinations of parameters for GaussianHMM regime detection.
    """
    for regimes in params["algo"]["regimes"]:
        for hmm_n_iter in common.algo_grid(params, "hmm_n_iter", [100]):
            for hmm_n_init in common.algo_grid(params, "hmm_n_init", [1]):
                for random_state in common.algo_grid(params, "random_state", [None]):
                    yield {
                        "regime_detection_algorithm": "hmm",
                        "hmm_emissions": "gaussian",
                        "regimes": regimes,
                        "hmm_n_iter": hmm_n_iter,
                        "hmm_n_init": hmm_n_init,
                        "random_state": random_state,
                    }


def hmm_param_generator(params: dict):
    generators = {"gaussian": gaussian_hmm_param_generator}
    if "hmm" in params["algo"]["regime_detection_algorithm"]:
        for hmm_emissions in params["algo"]["hmm_emissions"]:
            handler = generators.get(hmm_emissions)
            if not handler:
                raise ValueError(f"Unknown HMM emissions type {hmm_emissions}.")
            yield from handler(params)


def hmm_params_printout() -> dict:
    """
    Dict for writing heading of this algorithm. Each entry will be a
    column heading in an Excel sheet. Values are singleton lists with
    the heading to be used for the associated column. Keys should use
    the format "algoname_paramname".
    """
    return {
        "hmm_hmm_emissions": ["type of emissions"],
        "hmm_regimes": ["number of regimes"],
        "hmm_hmm_n_iter": ["number of iterations"],
        "hmm_hmm_n_init": ["random restarts"],
        "hmm_random_state": ["random_state"],
    }


def _valid_positive_int_list(algo_params: dict, key: str) -> bool:
    """True when ``key`` is omitted, empty, or a list of positive ints."""
    values = algo_params.get(key)
    if values is None or values == []:
        return True
    if not isinstance(values, list):
        logger.error(
            "'%s' in 'algo' must be type list[int]. Got type %s.", key, type(values)
        )
        return False
    if not all(
        isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in values
    ):
        logger.error("All entries of '%s' must be positive ints.", key)
        return False
    return True


def _valid_hmm_n_iter(algo_params: dict) -> bool:
    return _valid_positive_int_list(algo_params, "hmm_n_iter")


def _valid_hmm_n_init(algo_params: dict) -> bool:
    return _valid_positive_int_list(algo_params, "hmm_n_init")


def gaussian_hmm_input_validator(algo_params: dict) -> bool:
    """
    Returns True if algo_params contains a valid set of parameters
    for Gaussian HMM regime detection. May contain additional
    parameters as well.
    """
    valid = True
    if not common._valid_regimes(algo_params):
        valid = False
    if not _valid_hmm_n_iter(algo_params):
        valid = False
    if not _valid_hmm_n_init(algo_params):
        valid = False
    return valid


def hmm_input_validator(algo_params: dict) -> bool:
    """
    Validates algo_params for all HMM algorithms.
    """
    validators = {"gaussian": gaussian_hmm_input_validator}
    valid = True
    hmm_emissions = algo_params.get("hmm_emissions")
    if hmm_emissions is None:
        logger.error("'hmm_emissions' (list[str]) must be specified for HMM.")
        valid = False
    elif not isinstance(hmm_emissions, list):
        logger.error(
            "'hmm_emissions' must be type list[str]. Got type %s.", type(hmm_emissions)
        )
        valid = False
    elif not all(x in validators for x in hmm_emissions):
        logger.error(
            "At least one unknown choice of 'hmm_emissions' provided. Valid options are %s.",
            ", ".join(validators.keys()),
        )
        valid = False
    elif len(hmm_emissions) == 0:
        logger.error("'hmm_emissions' must be a nonempty list.")
        valid = False

    if valid:
        for e in hmm_emissions:
            if e in validators:
                if not validators[e](algo_params):
                    valid = False
    return valid


# Back-compat alias
_hmm_input_validator = hmm_input_validator
