"""Drives the workflow runner as a child process and relays its protocol.

Running out-of-process is what makes Cancel real and keeps a native crash in
torch, numba, or a BLAS kernel from taking the window down with it. The child
is the same ``gulfstream-replay`` entry point a user can run by hand, so what
the GUI does is always reproducible from a terminal.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from gulfstream.workflow import protocol as proto
from gulfstream.workflow.bundle import Workflow, save_workflow

#: Grace period between asking the child to stop and killing it.
_KILL_AFTER_MS = 4000


class RunController(QObject):
    """Launches, monitors, and cancels one workflow run at a time."""

    started = Signal(str, list)  # run_dir, stage names
    logged = Signal(str, str)  # level, message
    progressed = Signal(str, float, str)  # stage, fraction, note
    stageStarted = Signal(str)
    stageFinished = Signal(str, dict)
    prompted = Signal(str, str, dict)  # prompt id, kind, payload
    previewed = Signal(dict)
    resulted = Signal(str, dict)  # run_dir, run record
    failed = Signal(str, str)  # message, detail
    finished = Signal(str, float)  # status, elapsed seconds
    runningChanged = Signal(bool)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._buffer = ""
        self._workflow_file: Path | None = None
        self._cancelling = False
        self._temp_dir: tempfile.TemporaryDirectory | None = None

    # ---------------------------------------------------------------- state

    def is_running(self) -> bool:
        return (
            self._process is not None
            and self._process.state() != QProcess.ProcessState.NotRunning
        )

    # ---------------------------------------------------------------- start

    def start(
        self,
        workflow: Workflow,
        *,
        action: str = "detect",
        runs_root: str | Path | None = None,
    ) -> bool:
        """Launch a run. Returns False when one is already in flight."""
        if self.is_running():
            return False

        self._cancelling = False
        self._buffer = ""
        self._temp_dir = tempfile.TemporaryDirectory(prefix="gulfstream_gui_")
        self._workflow_file = save_workflow(
            workflow, Path(self._temp_dir.name) / "workflow.gsflow.yaml"
        )

        args = [
            "-m",
            "gulfstream.workflow.runner",
            str(self._workflow_file),
            "--action",
            action,
            "--ndjson",
            "--interactive-host",
        ]
        if runs_root is not None:
            args += ["--runs-root", str(runs_root)]

        process = QProcess(self)
        process.setProgram(sys.executable)
        process.setArguments(args)
        process.setWorkingDirectory(str(workflow.root_path()))
        process.readyReadStandardOutput.connect(self._read_stdout)
        process.readyReadStandardError.connect(self._read_stderr)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_process_error)
        self._process = process
        process.start()

        if not process.waitForStarted(10_000):
            self.failed.emit(
                "Could not start the analysis process.", process.errorString()
            )
            self._cleanup()
            return False
        self.runningChanged.emit(True)
        return True

    # ------------------------------------------------------------- messages

    def _read_stdout(self) -> None:
        if self._process is None:
            return
        self._buffer += bytes(self._process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._dispatch(line)

    def _read_stderr(self) -> None:
        if self._process is None:
            return
        text = bytes(self._process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        for line in text.splitlines():
            if line.strip():
                self.logged.emit("DEBUG", line.rstrip())

    def _dispatch(self, line: str) -> None:
        message = proto.parse_runner_message(line)
        if message is None:
            if line.strip():
                self.logged.emit("DEBUG", line.rstrip())
            return
        kind = str(message.t)
        if kind == proto.MessageType.STARTED:
            self.started.emit(message.run_dir, list(message.stages))
        elif kind == proto.MessageType.LOG:
            self.logged.emit(message.level, message.message)
        elif kind == proto.MessageType.PROGRESS:
            self.progressed.emit(message.stage, message.pct, message.note)
        elif kind == proto.MessageType.STAGE_START:
            self.stageStarted.emit(message.stage)
        elif kind == proto.MessageType.STAGE_DONE:
            self.stageFinished.emit(message.stage, dict(message.summary))
        elif kind == proto.MessageType.PROMPT:
            self.prompted.emit(message.id, str(message.kind), dict(message.payload))
        elif kind == proto.MessageType.PREVIEW:
            self.previewed.emit(dict(message.payload))
        elif kind == proto.MessageType.RESULT:
            self.resulted.emit(message.run_dir, dict(message.record))
        elif kind == proto.MessageType.ERROR:
            self.failed.emit(message.message, message.detail)
        elif kind == proto.MessageType.FINISHED:
            self.finished.emit(message.status, message.elapsed_s)

    # -------------------------------------------------------------- control

    def answer(self, prompt_id: str, value: Any) -> None:
        """Reply to an interactive prompt from the refinement stage."""
        self._write(proto.Answer(id=prompt_id, value=value))

    def cancel(self) -> None:
        """Ask the run to stop, then kill it if it does not."""
        if not self.is_running() or self._cancelling:
            return
        self._cancelling = True
        self.logged.emit("WARNING", "Stopping the analysis...")
        self._write(proto.Cancel())
        if self._process is not None:
            self._process.terminate()
            QTimer.singleShot(_KILL_AFTER_MS, self._force_kill)

    def _force_kill(self) -> None:
        if self.is_running() and self._process is not None:
            self.logged.emit("WARNING", "Analysis did not stop cleanly; ending it.")
            self._process.kill()

    def _write(self, message: Any) -> None:
        if self._process is None:
            return
        self._process.write((message.model_dump_json() + "\n").encode("utf-8"))

    # --------------------------------------------------------------- finish

    def _on_process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.failed.emit(
                "Could not start the analysis process.",
                self._process.errorString() if self._process else "",
            )

    def _on_finished(self, exit_code: int, status: QProcess.ExitStatus) -> None:
        if self._buffer.strip():
            self._dispatch(self._buffer)
            self._buffer = ""
        if status == QProcess.ExitStatus.CrashExit and not self._cancelling:
            self.failed.emit(
                "The analysis stopped unexpectedly.",
                "The underlying computation crashed. The application is unaffected; "
                "check the log above for the last step that ran.",
            )
            self.finished.emit("crashed", 0.0)
        elif self._cancelling:
            self.finished.emit("cancelled", 0.0)
        self._cleanup()

    def _cleanup(self) -> None:
        if self._process is not None:
            self._process.deleteLater()
            self._process = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
        self._workflow_file = None
        self.runningChanged.emit(False)
