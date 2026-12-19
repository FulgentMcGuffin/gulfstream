#!/usr/bin/env python3
"""ralph.py — fresh-context agent loop with external verification (Windows/PowerShell-safe).

Example:
  python ralph.py --agent claude,cursor --claude-model claude-sonnet-5-5 ^
      --cursor-model <name-from-`agent models`> --max-iters 6 ^
      --gate "uv run pytest -x -q && uv run mypy src"

Stop cleanly after the current iteration:  New-Item .ralph\\STOP -ItemType File
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd()
STATE = ROOT / ".ralph"
STOP = STATE / "STOP"
PLAN = ROOT / "IMPLEMENTATION_PLAN.md"
CHISLE = Path.home() / ".claude/plugins/cache/chisle/chisle/3.1.0/skills/chisle/SKILL.md"


def emit(msg: str) -> None:
    """Print one loop message, prefixed with the local time."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{stamp} {msg}", flush=True)


def sh(cmd: list[str] | str, **kw) -> subprocess.CompletedProcess:
    """Run a command in the repo root, decoding output as UTF-8 (not the Windows codepage)."""
    return subprocess.run(
        cmd, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
        capture_output=True, shell=isinstance(cmd, str), **kw,
    )


def head() -> str:
    return sh(["git", "rev-parse", "HEAD"]).stdout.strip()


def dirty() -> bool:
    return bool(sh(["git", "status", "--porcelain"]).stdout.strip())


def open_items() -> int:
    """Count unchecked '- [ ]' items; -1 if the plan file is missing."""
    if not PLAN.exists():
        return -1
    text = PLAN.read_text(encoding="utf-8-sig")  # tolerate a BOM from PowerShell
    return len(re.findall(r"^\s*[-*] \[ \]", text, re.M))


def compose_prompt(prompt: str, chisle: bool) -> Path:
    """Write (optional) chisle ruleset + task prompt to .ralph/prompt.md for both agents."""
    head = CHISLE.read_text(encoding="utf-8") + "\n\n---\n\n" if chisle else ""
    out = STATE / "prompt.md"
    out.write_text(head + Path(prompt).read_text(encoding="utf-8-sig"), encoding="utf-8")
    return out


def exe(name: str) -> str:
    """Resolve an executable via PATH/PATHEXT so Windows .cmd/.exe shims are found."""
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"'{name}' not found on PATH. Install it, open a new terminal, and retry.")
    return path


def build_cmd(agent: str, prompt_file: Path, a: argparse.Namespace) -> tuple[list[str], str | None]:
    """Returns (argv, stdin_text)."""
    if agent == "claude":
        argv = [exe("claude"), "-p", "--output-format", "stream-json", "--verbose",
                "--dangerously-skip-permissions", "--max-turns", str(a.max_turns)]
        if a.claude_model:
            argv += ["--model", a.claude_model]
        return argv, prompt_file.read_text(encoding="utf-8-sig")
    if agent == "cursor":
        argv = [exe("agent"), "-p", "--force", "--trust",
                "--output-format", "stream-json", "--workspace", str(ROOT)]
        if a.cursor_model:
            argv += ["--model", a.cursor_model]
        # Cursor takes the prompt positionally; keep argv short and let the agent read the file.
        argv.append(f"Read {prompt_file.relative_to(ROOT).as_posix()} and follow it exactly.")
        return argv, None
    raise SystemExit(f"unknown agent '{agent}' (use claude and/or cursor)")


def run_iteration(i: int, agent: str, a: argparse.Namespace) -> tuple[int, float, str]:
    """Run one agent invocation. Returns (exit_code, cost_usd, model_seen)."""
    argv, stdin = build_cmd(agent, Path(a.prompt), a)
    log = STATE / f"iter-{i:04d}-{agent}.jsonl"
    cost, model = 0.0, "?"
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(
            argv, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.PIPE if stdin else None,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if stdin:
            p.stdin.write(stdin)
            p.stdin.close()
        deadline = time.monotonic() + a.iter_timeout
        for line in p.stdout:  # stream so you can `Get-Content -Wait` the log
            f.write(line)
            f.flush()
            try:
                ev = json.loads(line)
                if ev.get("type") == "system" and ev.get("model"):
                    model = str(ev["model"])
                if ev.get("type") == "result":
                    cost = float(ev.get("total_cost_usd") or 0.0)
            except (json.JSONDecodeError, ValueError, AttributeError):
                pass
            if time.monotonic() > deadline:
                p.kill()
                emit(f"[{i}] iteration timeout")
                break
        rc = p.wait()
    return rc, cost, model


def gate(cmd: str) -> bool:
    r = sh(cmd)
    if r.returncode:
        (STATE / "last_gate_failure.txt").write_text(
            r.stdout[-8000:] + r.stderr[-8000:], encoding="utf-8")
    else:
        (STATE / "last_gate_failure.txt").unlink(missing_ok=True)  # don't mislead the next iteration
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Ralph loop driver")
    ap.add_argument("--agent", default="claude", help="claude | cursor | comma list to rotate")
    ap.add_argument("--prompt", default="PROMPT.md")
    ap.add_argument("--claude-model", help="e.g. opus, sonnet, claude-sonnet-5-5")
    ap.add_argument("--cursor-model", help="a name from `agent models`")
    ap.add_argument("--max-iters", type=int, default=30)
    ap.add_argument("--max-turns", type=int, default=60, help="claude only")
    ap.add_argument("--iter-timeout", type=int, default=1800, help="seconds per iteration")
    ap.add_argument("--max-cost", type=float, default=25.0, help="USD cap (claude only reports cost)")
    ap.add_argument("--stall-limit", type=int, default=3, help="stop after N iterations with no commit")
    ap.add_argument("--gate", default="uv run pytest -x -q", help="verification command; exit 0 = pass")
    ap.add_argument("--no-chisle", action="store_true", help="skip the chisle ruleset (on by default)")
    a = ap.parse_args()

    if not Path(a.prompt).exists():
        raise SystemExit(f"Prompt file '{a.prompt}' not found in {ROOT}")

    STATE.mkdir(exist_ok=True)
    a.prompt = str(compose_prompt(a.prompt, not a.no_chisle))
    chisle = "off" if a.no_chisle else "on"
    agents =[x.strip() for x in a.agent.split(",") if x.strip()]
    spent, stalls = 0.0, 0

    for i in range(1, a.max_iters + 1):
        if STOP.exists():
            emit("STOP file present")
            return 130
        agent = agents[(i - 1) % len(agents)]
        before = head()
        emit(f"[{i}] {agent} start chisle={chisle}")
        t0 = time.monotonic()
        rc, cost, model = run_iteration(i, agent, a)
        spent += cost

        if dirty():  # safety net if the agent forgot to commit
            sh(["git", "add", "-A"])
            sh(["git", "commit", "-qm", f"ralph: iter {i} (uncommitted work)"])

        progressed = head() != before
        stalls = 0 if progressed else stalls + 1
        ok = gate(a.gate)
        left = open_items()
        emit(f"[{i}] {agent} model={model} rc={rc} {time.monotonic() - t0:.0f}s "
             f"${cost:.2f} (total ${spent:.2f}) progressed={progressed} "
             f"gate={'ok' if ok else 'FAIL'} open={left}")

        if left == 0 and ok:
            emit("DONE: plan empty and gate green")
            return 0
        if stalls >= a.stall_limit:
            emit(f"STALLED: no commits for {stalls} iterations")
            return 2
        if spent > a.max_cost:
            emit("BUDGET exceeded")
            return 3
    emit("max iterations reached")
    return 1


if __name__ == "__main__":
    sys.exit(main())