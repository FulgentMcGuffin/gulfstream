"""User prompts for interactive Graph 2 retrain.

Prompting is routed through a swappable :class:`PromptProvider`. The default
reads stdin exactly as before; a host (the desktop GUI, a notebook widget) can
install its own provider to answer the same questions from a dialog without any
change to :mod:`gulfstream.pipelines.graph2.loop`.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Protocol

import numpy as np
import polars as pl

from gulfstream.common import frames

QUIT_WORDS = ("q", "quit", "exit", "stop")


class PromptProvider(Protocol):
    """Answers the two questions interactive Graph 2 asks each iteration."""

    def ask_regime(self, *, bkpts: list[int], suggested: int) -> str:
        """Regime index to break, as a string; a word in :data:`QUIT_WORDS` stops."""
        ...

    def ask_features(
        self,
        *,
        regime: int,
        feature_columns: list[str],
        suggested: list[str],
    ) -> list[str]:
        """Features to retrain on; ``suggested`` are the highest-error ones."""
        ...


class StdinPromptProvider:
    """Console prompting — the historical behaviour, unchanged."""

    def ask_regime(self, *, bkpts: list[int], suggested: int) -> str:
        regime = input(
            f"Enter a regime number to break. Valid regime numbers are between 0 and "
            f"{len(bkpts)} inclusive. Suggested: regime {suggested}. "
            "Or enter 'q' to quit. "
        )
        while not self._valid_regime(regime, len(bkpts)):
            if not regime.isdigit() and regime.lower() not in QUIT_WORDS:
                prefix = "Invalid input."
            else:
                prefix = (
                    "Invalid regime number. Regime number must be between 0 and "
                    f"{len(bkpts)} inclusive."
                )
            regime = input(
                f"{prefix} Enter a regime number to break. Valid regime numbers are "
                f"between 0 and {len(bkpts)} inclusive. Suggested: regime {suggested}. "
                "Or enter 'q' to quit. "
            )
        return regime.lower()

    def ask_features(
        self,
        *,
        regime: int,
        feature_columns: list[str],
        suggested: list[str],
    ) -> list[str]:
        while True:
            print(
                "Valid features to retrain on:\n" + ",\n".join(feature_columns) + "\n"
            )
            print(
                f"Highest error features in regime {regime} are:\n"
                + ",\n".join(suggested)
            )
            answer = input(
                "Enter a list of features, separated by a comma and space, to "
                "retrain on. Or press enter to use highest error features "
                "listed above. "
            )
            if not answer.strip():
                return list(suggested)
            if not all(word.strip() for word in answer.split(", ")):
                continue
            requested = list({word.strip() for word in answer.split(", ")})
            invalid = [c for c in requested if c not in feature_columns]
            if requested and not invalid:
                return requested
            if not requested:
                print("No valid columns provided.")
            if invalid:
                print(
                    "The following requested features are not valid: "
                    + ", ".join(invalid)
                )

    @staticmethod
    def _valid_regime(answer: str, n_bkpts: int) -> bool:
        if answer.lower() in QUIT_WORDS:
            return True
        return answer.isdigit() and 0 <= int(answer) <= n_bkpts


_provider: PromptProvider = StdinPromptProvider()


def get_prompt_provider() -> PromptProvider:
    """The provider currently answering interactive Graph 2 questions."""
    return _provider


def set_prompt_provider(provider: PromptProvider | None) -> PromptProvider:
    """Install ``provider`` (None restores stdin); returns the previous one."""
    global _provider
    previous = _provider
    _provider = provider if provider is not None else StdinPromptProvider()
    return previous


@contextmanager
def prompt_provider(provider: PromptProvider) -> Iterator[PromptProvider]:
    """Scope a provider to a block, restoring the previous one on exit."""
    previous = set_prompt_provider(provider)
    try:
        yield provider
    finally:
        set_prompt_provider(previous)


def worst_features_for_regime(
    df: pl.DataFrame,
    loss_matrix: np.ndarray,
    regime: int,
    num_worst_features: int,
) -> list[str]:
    """Highest-error features in ``regime``, worst first."""
    feat_cols = frames.feature_columns(df)
    k = min(num_worst_features, loss_matrix.shape[0])
    column = loss_matrix[:, regime]
    idx = np.argpartition(column, -k)[-k:]
    idx = idx[np.argsort(column[idx])[::-1]]
    return [feat_cols[i] for i in idx]


def _get_user_requested_regime(bkpts: list[int], suggested: int) -> str:
    return _provider.ask_regime(bkpts=list(bkpts), suggested=int(suggested))


def _get_user_requested_features(
    df: pl.DataFrame,
    loss_matrix: np.ndarray,
    regime: int,
    num_worst_features: int,
) -> list[str]:
    return _provider.ask_features(
        regime=int(regime),
        feature_columns=frames.feature_columns(df),
        suggested=worst_features_for_regime(
            df, loss_matrix, regime, num_worst_features
        ),
    )
