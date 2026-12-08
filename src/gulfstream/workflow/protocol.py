"""NDJSON message protocol between the workflow runner and its host.

The runner writes one JSON object per line to stdout and reads answers from
stdin. Keeping both sides on these models means the GUI never parses raw text,
and the same runner drives a plain-text CLI replay.
"""

from __future__ import annotations

import json
import logging
import sys
from enum import StrEnum
from typing import IO, Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class MessageType(StrEnum):
    """Discriminator values for :data:`RunnerMessage` and :data:`HostMessage`."""

    STARTED = "started"
    LOG = "log"
    PROGRESS = "progress"
    STAGE_START = "stage_start"
    STAGE_DONE = "stage_done"
    PROMPT = "prompt"
    PREVIEW = "preview"
    RESULT = "result"
    ERROR = "error"
    FINISHED = "finished"
    ANSWER = "answer"
    CANCEL = "cancel"


class PromptKind(StrEnum):
    """Interactive Graph 2 questions the host may be asked to answer."""

    REGIME = "regime"
    FEATURES = "features"


class _Msg(BaseModel):
    model_config = ConfigDict(extra="allow")


class Started(_Msg):
    t: Literal[MessageType.STARTED] = MessageType.STARTED
    run_id: str
    run_dir: str
    action: str
    stages: list[str] = Field(default_factory=list)


class Log(_Msg):
    t: Literal[MessageType.LOG] = MessageType.LOG
    level: str = "INFO"
    logger: str = ""
    message: str = ""


class Progress(_Msg):
    t: Literal[MessageType.PROGRESS] = MessageType.PROGRESS
    stage: str = ""
    pct: float = Field(default=0.0, ge=0.0, le=1.0)
    note: str = ""


class StageStart(_Msg):
    t: Literal[MessageType.STAGE_START] = MessageType.STAGE_START
    stage: str


class StageDone(_Msg):
    t: Literal[MessageType.STAGE_DONE] = MessageType.STAGE_DONE
    stage: str
    summary: dict[str, Any] = Field(default_factory=dict)


class Prompt(_Msg):
    t: Literal[MessageType.PROMPT] = MessageType.PROMPT
    id: str
    kind: PromptKind
    payload: dict[str, Any] = Field(default_factory=dict)


class Preview(_Msg):
    t: Literal[MessageType.PREVIEW] = MessageType.PREVIEW
    payload: dict[str, Any] = Field(default_factory=dict)


class Result(_Msg):
    t: Literal[MessageType.RESULT] = MessageType.RESULT
    run_dir: str
    record: dict[str, Any] = Field(default_factory=dict)


class Error(_Msg):
    t: Literal[MessageType.ERROR] = MessageType.ERROR
    message: str
    detail: str = ""


class Finished(_Msg):
    t: Literal[MessageType.FINISHED] = MessageType.FINISHED
    status: str = "ok"
    elapsed_s: float = 0.0


class Answer(_Msg):
    t: Literal[MessageType.ANSWER] = MessageType.ANSWER
    id: str
    value: Any = None


class Cancel(_Msg):
    t: Literal[MessageType.CANCEL] = MessageType.CANCEL


RunnerMessage = Annotated[
    Union[
        Started,
        Log,
        Progress,
        StageStart,
        StageDone,
        Prompt,
        Preview,
        Result,
        Error,
        Finished,
    ],
    Field(discriminator="t"),
]
HostMessage = Annotated[Union[Answer, Cancel], Field(discriminator="t")]

_RUNNER_ADAPTER: TypeAdapter[RunnerMessage] = TypeAdapter(RunnerMessage)
_HOST_ADAPTER: TypeAdapter[HostMessage] = TypeAdapter(HostMessage)


def parse_runner_message(line: str) -> RunnerMessage | None:
    """Parse one stdout line; returns None for blank or non-protocol noise."""
    line = line.strip()
    if not line or not line.startswith("{"):
        return None
    try:
        return _RUNNER_ADAPTER.validate_python(json.loads(line))
    except Exception:
        return None


def parse_host_message(line: str) -> HostMessage | None:
    """Parse one stdin line sent by the host."""
    line = line.strip()
    if not line or not line.startswith("{"):
        return None
    try:
        return _HOST_ADAPTER.validate_python(json.loads(line))
    except Exception:
        return None


class Emitter:
    """Writes protocol messages as NDJSON lines, flushing each one.

    Flushing per line is what makes the host's log pane feel live; the pipelines
    are long-running and buffered output would arrive only at exit.
    """

    def __init__(self, stream: IO[str] | None = None) -> None:
        self._stream = stream if stream is not None else sys.stdout

    def emit(self, message: BaseModel) -> None:
        self._stream.write(message.model_dump_json() + "\n")
        self._stream.flush()

    def log(
        self, message: str, *, level: str = "INFO", logger: str = "gulfstream"
    ) -> None:
        self.emit(Log(level=level, logger=logger, message=message))


class EmitterLogHandler(logging.Handler):
    """Bridges stdlib logging into the protocol.

    Installing this on the root logger turns every existing ``logger.info`` call
    across the pipelines into a streamed ``log`` message for free.
    """

    def __init__(self, emitter: Emitter, level: int = logging.INFO) -> None:
        super().__init__(level)
        self._emitter = emitter

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        try:
            self._emitter.emit(
                Log(
                    level=record.levelname,
                    logger=record.name,
                    message=self.format(record),
                )
            )
        except Exception:  # never let logging break a run
            pass


__all__ = [
    "Answer",
    "Cancel",
    "Emitter",
    "EmitterLogHandler",
    "Error",
    "Finished",
    "HostMessage",
    "Log",
    "MessageType",
    "Preview",
    "Progress",
    "Prompt",
    "PromptKind",
    "Result",
    "RunnerMessage",
    "StageDone",
    "StageStart",
    "Started",
    "parse_host_message",
    "parse_runner_message",
]
