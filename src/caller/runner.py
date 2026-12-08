"""Place the calls: start the worker, dispatch one job per scenario, wait for each."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from livekit import api

from .agent import AGENT_NAME, MAX_CALL_SECONDS, CallJob
from .scenarios import Scenario

PAUSE_BETWEEN_CALLS = 3.0  # seconds, so the clinic's line is free again
CALL_FILES = ("call.json", "recording.ogg", "transcript.txt", "review.json")


def select_scenarios(scenarios: list[Scenario], wanted_ids: list[str]) -> list[tuple[int, Scenario]]:
    """Pick scenarios by id (all of them if none are named), each with its fixed number.

    The number is the scenario's position in the scenario file, so a call's
    folder name stays the same whether it is run alone or with the others.
    """
    known = [scenario.id for scenario in scenarios]
    unknown = [wanted for wanted in wanted_ids if wanted not in known]
    if unknown:
        raise ValueError(
            f"Unknown scenario: {', '.join(unknown)}. Choose from: {', '.join(known)}."
        )
    return [
        (number, scenario)
        for number, scenario in enumerate(scenarios, start=1)
        if not wanted_ids or scenario.id in wanted_ids
    ]


class Worker:
    """The LiveKit agent worker, run as a subprocess with its output saved to a log."""

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._registered = threading.Event()
        self._process: subprocess.Popen[str] | None = None

    def __enter__(self) -> Worker:
        self._process = subprocess.Popen(
            [sys.executable, "-m", "caller.agent", "start"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        threading.Thread(target=self._copy_output, daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        assert self._process is not None
        self._process.terminate()
        try:
            self._process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._process.kill()

    def _copy_output(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        with open(self._log_path, "w", encoding="utf-8") as log:
            for line in self._process.stdout:
                log.write(line)
                log.flush()
                if "registered worker" in line:
                    self._registered.set()

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def wait_until_ready(self, timeout: float = 60.0) -> None:
        """Block until the worker has registered with LiveKit and can take jobs."""
        deadline = time.monotonic() + timeout
        while not self._registered.is_set():
            if not self.alive or time.monotonic() > deadline:
                raise RuntimeError(
                    f"The agent worker did not connect to LiveKit. See {self._log_path}."
                )
            time.sleep(0.2)


async def place_calls(selected: list[tuple[int, Scenario]], out_dir: Path) -> list[dict[str, Any]]:
    """Make one call per selected scenario, in order, and return each call's summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    with Worker(out_dir / "worker.log") as worker:
        await asyncio.to_thread(worker.wait_until_ready)

        async with api.LiveKitAPI() as livekit:
            for number, scenario in selected:
                call_dir = out_dir / f"{number:02d}-{scenario.id}"
                for name in CALL_FILES:  # a stale call.json would look like a finished call
                    (call_dir / name).unlink(missing_ok=True)

                print(f"[{number:02d}] {scenario.title}: calling as {scenario.persona.name}...")
                job = CallJob(scenario_id=scenario.id, call_dir=str(call_dir.resolve()))
                await livekit.agent_dispatch.create_dispatch(
                    api.CreateAgentDispatchRequest(
                        agent_name=AGENT_NAME,
                        room=f"call-{scenario.id}-{uuid.uuid4().hex[:8]}",
                        metadata=job.to_metadata(),
                    )
                )
                summary = await _wait_for_call(call_dir, worker)
                summaries.append(summary)
                print(f"     {_describe(summary)}")
                await asyncio.sleep(PAUSE_BETWEEN_CALLS)

    return summaries


async def _wait_for_call(call_dir: Path, worker: Worker) -> dict[str, Any]:
    """Wait for the worker to write call.json, which it does last of all."""
    summary_file = call_dir / "call.json"
    deadline = time.monotonic() + MAX_CALL_SECONDS + 120
    while time.monotonic() < deadline:
        if summary_file.exists():
            try:
                return json.loads(summary_file.read_text(encoding="utf-8"))
            except ValueError:
                pass  # still being written; read it on the next pass
        if not worker.alive:
            return {"status": "failed", "error": "The agent worker stopped; see worker.log."}
        await asyncio.sleep(0.5)
    return {"status": "failed", "error": "Timed out waiting for the call to finish."}


def _describe(summary: dict[str, Any]) -> str:
    if summary["status"] != "completed":
        return f"FAILED: {summary.get('error', 'unknown error')}"
    seconds = int(summary["duration_seconds"])
    return f"done: {seconds // 60}:{seconds % 60:02d}, {len(summary['turns'])} turns"
