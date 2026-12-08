"""The LiveKit worker: dials the clinic and holds the conversation as a patient.

Run on its own with ``python -m caller.agent dev``; normally ``caller run`` starts
it for you and dispatches one job per scenario.

The voice pipeline is speech-to-text -> LLM -> text-to-speech (no speech-to-speech
model). From this bot's point of view the clinic's phone agent is the "user".
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime
import json
import logging
import os
import time
from collections.abc import AsyncGenerator, Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv
from livekit import api
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    ModelSettings,
    RunContext,
    StopResponse,
    TurnHandlingOptions,
    cli,
    function_tool,
    inference,
    llm,
    room_io,
)
from livekit.agents.voice.events import CloseEvent, UserStateChangedEvent, UserTurnExceededEvent

from .artifacts import CallRecord, save_call
from .config import TARGET_NUMBER, Settings, ensure_allowed, load_settings
from .persona import build_instructions
from .scenarios import Scenario, get_scenario

load_dotenv(find_dotenv(usecwd=True))
logger = logging.getLogger("caller.agent")

AGENT_NAME = "patient-caller"
CLINIC_IDENTITY = "clinic-phone-agent"

MAX_CALL_SECONDS = 300  # hard stop, so a stuck call cannot run on
GREETING_WAIT = 6.0  # if the clinic says nothing after picking up, the caller says hello
SILENCE_BEFORE_NUDGE = 12.0  # dead air before the caller asks whether anyone is there
BARGE_IN_AFTER = 8.0  # an impatient caller cuts in once the agent has talked this long
MAX_BARGE_INS = 3
QUIET_BEFORE_HANGUP = 1.5  # let the clinic finish its goodbye before hanging up
MAX_GOODBYE_WAIT = 6.0


@dataclass(frozen=True)
class CallJob:
    """What the runner tells the worker about one call, sent as dispatch metadata."""

    scenario_id: str
    call_dir: str  # folder that receives this call's recording and transcript

    def to_metadata(self) -> str:
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_metadata(cls, metadata: str) -> CallJob:
        try:
            return cls(**json.loads(metadata))
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Job metadata must name a scenario_id and call_dir, got {metadata!r}."
            ) from error


@dataclass
class _CallState:
    """Facts about a call in progress that are needed when it is saved."""

    job: CallJob
    scenario: Scenario
    models: dict[str, str]
    answered_at: float | None = None
    close_reason: str = "unknown"
    error: str | None = None


# One job runs per process; keyed by job id so the end-of-session hook can find its call.
_calls: dict[str, _CallState] = {}


def turn_handling_for(scenario: Scenario) -> TurnHandlingOptions:
    """Turn-taking settings for a scenario (the turn detector model is added at call time).

    The other side is itself a voice agent that pauses mid-turn while it looks
    things up, so we wait a little longer than the defaults before replying.
    """
    options = TurnHandlingOptions(endpointing={"min_delay": 0.5, "max_delay": 3.0})
    if scenario.barge_in:
        # Fires PatientCaller.on_user_turn_exceeded while the agent is still talking.
        options["user_turn_limit"] = {"max_duration": BARGE_IN_AFTER}
    return options


class PatientCaller(Agent):
    """The simulated patient. Speaks only when spoken to, and hangs up when done."""

    def __init__(self, scenario: Scenario) -> None:
        super().__init__(instructions=build_instructions(scenario, datetime.date.today()))
        self._scenario = scenario
        self._ending = False
        self._clinic_has_spoken = False
        self._reply_had_words = False
        self._barge_ins = 0
        self._tasks: set[asyncio.Task[None]] = set()

    # -- hooks called by the worker --------------------------------------------------

    def call_answered(self) -> None:
        """Start the timers that only make sense once the clinic has picked up."""
        self._spawn(self._speak_first_if_nobody_greets())
        self._spawn(self._stop_at_time_limit())

    def clinic_spoke(self) -> None:
        self._clinic_has_spoken = True

    def line_went_quiet(self) -> None:
        """Both sides have been silent for SILENCE_BEFORE_NUDGE seconds."""
        if not self._ending and self._clinic_has_spoken:
            self._spawn(self._check_the_line())

    # -- pipeline hooks --------------------------------------------------------------

    async def llm_node(
        self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncGenerator[llm.ChatChunk | str | Any, None]:
        """Pass the LLM stream through, noting whether the reply contains spoken words.

        ``end_call`` uses this to tell whether a goodbye was already said out loud.
        """
        self._reply_had_words = False
        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            # Chunks are plain text, LLM deltas, or flush markers with no text at all.
            delta = getattr(chunk, "delta", None)
            text = chunk if isinstance(chunk, str) else getattr(delta, "content", None)
            if text and text.strip():
                self._reply_had_words = True
            yield chunk

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        # Once we have said goodbye, do not answer anything else the clinic says.
        if self._ending:
            raise StopResponse()

    async def on_user_turn_exceeded(self, ev: UserTurnExceededEvent) -> None:
        """Barge in: the agent has talked for BARGE_IN_AFTER seconds without a pause."""
        if self._ending or self._barge_ins >= MAX_BARGE_INS:
            return
        self._barge_ins += 1
        logger.info("barging in after %.1fs of agent speech", ev.duration)
        await self.session.generate_reply(
            user_input=ev.transcript,
            instructions=(
                "The agent is still talking and you have run out of patience. Cut in right "
                "now with one short sentence that pulls it back to what you want."
            ),
            allow_interruptions=False,
            tool_choice="none",
        )

    @function_tool
    async def end_call(self, ctx: RunContext, parting_words: str) -> None:
        """Say goodbye and hang up the phone.

        Use this only when the conversation is finished: you have covered what you
        called about, or the agent clearly cannot help any further. Never use it
        while the agent is checking something or waiting for your answer.

        Args:
            parting_words: The short thank-you and goodbye to say before hanging up,
                in your own words.
        """
        if self._ending:
            return
        self._ending = True
        # Read this before waiting: a later reply would reset it.
        already_said_something = self._reply_had_words
        await ctx.wait_for_playout()
        self._spawn(self._say_goodbye_and_hang_up(None if already_said_something else parting_words))

    # -- internals -------------------------------------------------------------------

    def _spawn(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _say_goodbye_and_hang_up(self, parting_words: str | None) -> None:
        if parting_words:
            await self.session.say(parting_words, allow_interruptions=False)
        await self._hang_up_after_the_last_word()

    async def _hang_up_after_the_last_word(self) -> None:
        """Hang up once the clinic has been quiet for a moment, so its goodbye is recorded."""
        quiet_since = time.monotonic()
        deadline = quiet_since + MAX_GOODBYE_WAIT
        while time.monotonic() < deadline:
            if self.session.user_state == "speaking":
                quiet_since = time.monotonic()
            elif time.monotonic() - quiet_since >= QUIET_BEFORE_HANGUP:
                break
            await asyncio.sleep(0.1)
        self.session.shutdown()

    async def _wrap_up(self, instructions: str) -> None:
        """End the call from our side with one last spoken sentence."""
        if self._ending:
            return
        self._ending = True
        await self.session.generate_reply(
            instructions=instructions, allow_interruptions=False, tool_choice="none"
        )
        await self._hang_up_after_the_last_word()

    async def _speak_first_if_nobody_greets(self) -> None:
        await asyncio.sleep(GREETING_WAIT)
        if not self._clinic_has_spoken and not self._ending:
            self._clinic_has_spoken = True  # from here on, silence is handled by nudges
            self.session.generate_reply(
                instructions="Nobody has spoken yet. Say hello and ask if anyone is there."
            )

    async def _check_the_line(self) -> None:
        await self.session.generate_reply(
            instructions="The line has gone quiet. Ask whether they are still there, briefly."
        )
        await asyncio.sleep(SILENCE_BEFORE_NUDGE)
        if self.session.user_state == "away":
            await self._wrap_up("Still nobody there. Say you will call back later, and goodbye.")

    async def _stop_at_time_limit(self) -> None:
        await asyncio.sleep(MAX_CALL_SECONDS)
        await self._wrap_up(
            "You have to go now. Say so and say goodbye in one short sentence."
        )


async def dial(ctx: JobContext, trunk_id: str) -> None:
    """Call the test line and return once it is answered. No other number can be dialed."""
    await ctx.api.sip.create_sip_participant(
        api.CreateSIPParticipantRequest(
            room_name=ctx.room.name,
            sip_trunk_id=trunk_id,
            sip_call_to=ensure_allowed(TARGET_NUMBER),
            participant_identity=CLINIC_IDENTITY,
            participant_name="Clinic phone agent",
            wait_until_answered=True,
        )
    )


async def _hold_conversation(ctx: JobContext, state: _CallState, settings: Settings) -> None:
    await ctx.connect()

    turn_handling = turn_handling_for(state.scenario)
    turn_handling["turn_detection"] = inference.TurnDetector()
    session = AgentSession(
        stt=inference.STT(settings.stt_model, language="en"),
        llm=inference.LLM(settings.llm_model),
        tts=inference.TTS(settings.tts_model, voice=state.scenario.voice_id),
        turn_handling=turn_handling,
        user_away_timeout=SILENCE_BEFORE_NUDGE,
    )
    caller = PatientCaller(state.scenario)

    async def hang_up() -> None:
        # Deleting the room drops the phone leg, which hangs up the call.
        with contextlib.suppress(Exception):
            await ctx.delete_room()

    @session.on("close")
    def on_close(event: CloseEvent) -> None:
        state.close_reason = event.reason.value
        ctx.add_shutdown_callback(hang_up)
        ctx.shutdown(reason=event.reason.value)

    @session.on("user_state_changed")
    def on_user_state(event: UserStateChangedEvent) -> None:
        if state.answered_at is None:
            return  # still ringing
        if event.new_state == "speaking":
            caller.clinic_spoke()
        elif event.new_state == "away":
            caller.line_went_quiet()

    # Start listening before dialing, so the clinic's greeting is never missed.
    # record=True turns on LiveKit's in-process recorder, which captures both sides.
    starting = asyncio.create_task(
        session.start(
            agent=caller,
            room=ctx.room,
            room_options=room_io.RoomOptions(participant_identity=CLINIC_IDENTITY),
            record=True,
        )
    )
    try:
        await dial(ctx, settings.sip_trunk_id)
    except Exception:
        starting.cancel()
        raise

    state.answered_at = time.time()
    await starting
    caller.call_answered()
    # The clinic speaks first; the pipeline replies when its greeting ends.


async def _save_finished_call(ctx: JobContext) -> None:
    """End-of-session hook: write the recording, transcript and summary for this call."""
    state = _calls.pop(ctx.job.id, None)
    if state is None:
        return

    report = None
    with contextlib.suppress(RuntimeError):  # raised when no session was ever started
        report = ctx.make_session_report()

    record = CallRecord(
        scenario=state.scenario,
        history=report.chat_history.to_dict(exclude_timestamp=False)["items"] if report else [],
        recording=report.audio_recording_path if report else None,
        recording_started_at=report.audio_recording_started_at if report else None,
        answered_at=state.answered_at,
        ended_at=time.time(),
        close_reason=state.close_reason,
        models=state.models,
        error=state.error,
    )
    call_dir = Path(state.job.call_dir)
    try:
        summary = await asyncio.to_thread(save_call, call_dir, record)
    except Exception as error:
        logger.exception("could not save the call")
        failed = dataclasses.replace(record, recording=None, error=f"Could not save: {error}")
        summary = save_call(call_dir, failed)
    logger.info("call saved to %s (%s)", call_dir, summary["status"])


# Calls are placed one at a time, so one warm job process is enough.
server = AgentServer(num_idle_processes=1)


@server.rtc_session(agent_name=AGENT_NAME, on_session_end=_save_finished_call)
async def entrypoint(ctx: JobContext) -> None:
    job = CallJob.from_metadata(ctx.job.metadata)
    settings = load_settings(os.environ)
    state = _CallState(
        job=job,
        scenario=get_scenario(job.scenario_id),
        models={"stt": settings.stt_model, "llm": settings.llm_model, "tts": settings.tts_model},
    )
    _calls[ctx.job.id] = state
    try:
        await _hold_conversation(ctx, state, settings)
    except Exception as error:
        logger.exception("the call failed")
        if isinstance(error, api.SipCallError):  # busy, declined, no answer, trunk rejected
            state.error = f"The call did not connect (SIP {error.sip_status_code} {error.sip_status})."
        else:
            state.error = f"{type(error).__name__}: {error}"
        ctx.shutdown(reason="call failed")


if __name__ == "__main__":
    cli.run_app(server)
