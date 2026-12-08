"""Save one call's recording, transcript and summary to disk."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .audio import mix_to_mono_ogg
from .scenarios import Scenario
from .transcript import format_clock, render_transcript, turns_from_history

# Seconds of ringing kept before the clinic answers, so the greeting is never clipped.
RING_MARGIN = 0.5


@dataclass(frozen=True)
class CallRecord:
    """Everything the agent knows about a call once it has ended."""

    scenario: Scenario
    history: list[dict[str, Any]]  # LiveKit chat-history items
    recording: Path | None  # stereo file written by the session recorder
    recording_started_at: float | None  # Unix time of the recording's first sample
    answered_at: float | None  # Unix time the clinic picked up
    ended_at: float
    close_reason: str
    models: dict[str, str]
    error: str | None = None


def save_call(call_dir: Path, record: CallRecord) -> dict[str, Any]:
    """Write ``recording.ogg``, ``transcript.txt`` and ``call.json`` into ``call_dir``.

    The recording starts while the phone is still ringing, so the ringing is
    trimmed and transcript times are measured from the trimmed start: a time in
    the transcript is the same moment in the audio file. Returns the summary
    that was written to ``call.json``.
    """
    call_dir.mkdir(parents=True, exist_ok=True)
    scenario = record.scenario
    summary: dict[str, Any] = {
        "scenario": scenario.id,
        "title": scenario.title,
        "close_reason": record.close_reason,
        "models": record.models,
    }

    if record.error or record.recording is None or record.recording_started_at is None:
        summary |= {"status": "failed", "error": record.error or "No recording was made."}
    else:
        ringing = 0.0
        if record.answered_at is not None:
            ringing = max(0.0, record.answered_at - record.recording_started_at - RING_MARGIN)
        audio_start = record.recording_started_at + ringing

        duration = mix_to_mono_ogg(
            record.recording, call_dir / "recording.ogg", skip_seconds=ringing
        )
        turns = turns_from_history(record.history, audio_start)
        called_at = datetime.datetime.fromtimestamp(audio_start)

        header = [
            f"Scenario: {scenario.id} ({scenario.title})",
            f"Called: {called_at:%Y-%m-%d %H:%M}",
            f"Duration: {format_clock(duration)}",
            "AGENT is the clinic's phone agent under test. PATIENT is the caller bot.",
            "Times are minutes:seconds into recording.ogg.",
        ]
        (call_dir / "transcript.txt").write_text(
            render_transcript(turns, header=header), encoding="utf-8"
        )
        summary |= {
            "status": "completed",
            "called_at": called_at.isoformat(timespec="seconds"),
            "duration_seconds": round(duration, 1),
            "turns": [
                {
                    "at": format_clock(turn.start),
                    "speaker": turn.speaker,
                    "text": turn.text,
                    "interrupted": turn.interrupted,
                }
                for turn in turns
            ],
        }

    # Written last: the runner treats this file as the signal that the call has finished.
    (call_dir / "call.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
