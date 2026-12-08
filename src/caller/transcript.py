"""Turn the session's chat history into a timestamped, readable transcript."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Turn:
    speaker: str  # "AGENT" is the clinic's phone agent; "PATIENT" is our caller bot
    start: float  # seconds from the start of the recording
    text: str
    interrupted: bool = False


# From our bot's point of view the clinic is the "user" and the bot is the "assistant".
_SPEAKERS = {"user": "AGENT", "assistant": "PATIENT"}


def turns_from_history(items: Iterable[Mapping[str, Any]], recording_start: float) -> list[Turn]:
    """Build spoken turns from LiveKit chat-history items.

    ``recording_start`` is the Unix time of the first sample in the audio file, so
    each turn's ``start`` can be found directly in the recording.
    """
    turns: list[Turn] = []
    for item in items:
        speaker = _SPEAKERS.get(item.get("role", ""))
        if item.get("type") != "message" or speaker is None:
            continue
        text = " ".join(part for part in item.get("content", []) if isinstance(part, str)).strip()
        if not text:
            continue

        # Prefer when the speech began; fall back to when the item was logged.
        spoken_at = item.get("metrics", {}).get("started_speaking_at") or item["created_at"]
        turns.append(
            Turn(
                speaker=speaker,
                start=max(0.0, spoken_at - recording_start),
                text=text,
                interrupted=bool(item.get("interrupted", False)),
            )
        )
    return sorted(turns, key=lambda turn: turn.start)


def format_clock(seconds: float) -> str:
    """Format seconds as m:ss, the form used to point into a recording."""
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def render_transcript(turns: Iterable[Turn], *, header: Iterable[str]) -> str:
    """Render a plain-text transcript: header lines, a blank line, then one line per turn."""
    lines = [*header, ""]
    for turn in turns:
        cut_off = " -- [cut off]" if turn.interrupted else ""
        lines.append(f"[{format_clock(turn.start)}] {turn.speaker}: {turn.text}{cut_off}")
    return "\n".join(lines) + "\n"
