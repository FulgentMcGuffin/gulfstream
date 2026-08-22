"""Interactive Graph 2 prompting must stay on stdin by default and be swappable.

The GUI answers these questions from a dialog. The refactor that made that
possible must not change what happens for existing CLI and notebook users.
"""

from __future__ import annotations

import io
import json

import numpy as np
import polars as pl
import pytest

from gulfstream.pipelines.graph2 import interactive
from gulfstream.workflow.protocol import Answer, parse_runner_message
from gulfstream.workflow.runner import _StdinPromptBridge


@pytest.fixture(autouse=True)
def restore_default_provider():
    yield
    interactive.set_prompt_provider(None)


@pytest.fixture
def frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": pl.date_range(
                pl.date(2020, 1, 1), pl.date(2020, 1, 5), "1d", eager=True
            ),
            "alpha": [1.0, 2.0, 3.0, 4.0, 5.0],
            "beta": [5.0, 4.0, 3.0, 2.0, 1.0],
            "gamma": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )


def test_the_default_provider_still_reads_stdin(monkeypatch) -> None:
    answers = iter(["7"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert interactive._get_user_requested_regime([1, 2, 3, 4, 5, 6, 7, 8], 2) == "7"


def test_the_default_provider_re_prompts_on_bad_input(monkeypatch) -> None:
    answers = iter(["banana", "99", "1"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert interactive._get_user_requested_regime([1, 2], 0) == "1"


def test_quit_words_are_accepted(monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda *_: "Q")
    assert interactive._get_user_requested_regime([1, 2], 0) == "q"


def test_worst_features_are_ranked_worst_first(frame) -> None:
    # rows = features (alpha, beta, gamma), columns = regimes
    losses = np.array([[0.1, 5.0], [0.2, 9.0], [0.3, 0.4]])
    worst = interactive.worst_features_for_regime(
        frame, losses, regime=1, num_worst_features=2
    )
    assert worst == ["beta", "alpha"]


def test_a_custom_provider_replaces_stdin(frame) -> None:
    class Recording:
        def __init__(self) -> None:
            self.seen: list[tuple] = []

        def ask_regime(self, *, bkpts, suggested):
            self.seen.append(("regime", tuple(bkpts), suggested))
            return "3"

        def ask_features(self, *, regime, feature_columns, suggested):
            self.seen.append(
                ("features", regime, tuple(feature_columns), tuple(suggested))
            )
            return ["gamma"]

    provider = Recording()
    with interactive.prompt_provider(provider):
        assert interactive._get_user_requested_regime([10, 20], 1) == "3"
        losses = np.array([[1.0], [2.0], [3.0]])
        chosen = interactive._get_user_requested_features(frame, losses, 0, 2)

    assert chosen == ["gamma"]
    assert provider.seen[0] == ("regime", (10, 20), 1)
    assert provider.seen[1][0] == "features"
    # The provider is handed the suggestion, so a UI can pre-select it.
    assert set(provider.seen[1][3]) == {"gamma", "beta"}


def test_the_provider_is_restored_after_the_context_exits() -> None:
    before = interactive.get_prompt_provider()
    with interactive.prompt_provider(object()):
        assert interactive.get_prompt_provider() is not before
    assert interactive.get_prompt_provider() is before


def test_the_protocol_bridge_asks_and_waits_for_an_answer() -> None:
    out = io.StringIO()

    class Emitter:
        def emit(self, message):
            out.write(message.model_dump_json() + "\n")

    stdin = io.StringIO(
        Answer(id="p1", value="2").model_dump_json()
        + "\n"
        + Answer(id="p2", value=["alpha"]).model_dump_json()
        + "\n"
    )
    bridge = _StdinPromptBridge(Emitter(), stdin)

    assert bridge.ask_regime(bkpts=[1, 2, 3], suggested=2) == "2"
    assert bridge.ask_features(
        regime=1, feature_columns=["alpha", "beta"], suggested=["beta"]
    ) == ["alpha"]

    prompts = [parse_runner_message(line) for line in out.getvalue().splitlines()]
    assert [str(p.kind) for p in prompts] == ["regime", "features"]
    assert prompts[0].payload["suggested"] == 2
    assert prompts[1].payload["feature_columns"] == ["alpha", "beta"]


def test_a_closed_connection_cancels_rather_than_hanging() -> None:
    from gulfstream.workflow.runner import RunCancelled

    class Emitter:
        def emit(self, message):
            pass

    bridge = _StdinPromptBridge(Emitter(), io.StringIO(""))
    with pytest.raises(RunCancelled):
        bridge.ask_regime(bkpts=[1], suggested=0)


def test_a_cancel_message_stops_a_pending_prompt() -> None:
    from gulfstream.workflow.runner import RunCancelled

    class Emitter:
        def emit(self, message):
            pass

    stdin = io.StringIO(json.dumps({"t": "cancel"}) + "\n")
    bridge = _StdinPromptBridge(Emitter(), stdin)
    with pytest.raises(RunCancelled):
        bridge.ask_regime(bkpts=[1], suggested=0)
