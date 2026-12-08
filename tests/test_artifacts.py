import json

import numpy as np
import pytest
from audio_helpers import RATE, read_ogg, rms, silence, tone, write_stereo_ogg

from caller.artifacts import CallRecord, save_call
from caller.scenarios import Persona, Scenario

AUDIBLE = 0.05

SCENARIO = Scenario(
    id="refill-request",
    title="Refill of a regular prescription",
    voice_id="voice-id-123",
    persona=Persona(
        name="Dana Whitfield",
        date_of_birth="July 2, 1968",
        phone="415-555-0188",
        manner="Calm.",
    ),
    goal="Request a refill.",
)

RECORDING_STARTED = 1_000.0
ANSWERED = 1_005.5  # the phone rang for five and a half seconds


def message(role, text, started):
    return {
        "id": "item_x",
        "type": "message",
        "role": role,
        "content": [text],
        "interrupted": False,
        "extra": {},
        "metrics": {"started_speaking_at": started},
        "created_at": started,
    }


@pytest.fixture
def answered_call(tmp_path):
    """Six seconds of ringing, then the clinic speaks for a second, then the patient."""
    recording = tmp_path / "audio.ogg"
    write_stereo_ogg(
        recording,
        left=np.concatenate([silence(6.0), tone(1.0), silence(1.0)]),
        right=np.concatenate([silence(7.0), tone(1.0)]),
    )
    return CallRecord(
        scenario=SCENARIO,
        history=[
            message("user", "Thank you for calling.", started=1_006.0),
            message("assistant", "Hi, I need a refill.", started=1_007.0),
        ],
        recording=recording,
        recording_started_at=RECORDING_STARTED,
        answered_at=ANSWERED,
        ended_at=1_008.0,
        close_reason="user_initiated",
        models={"stt": "deepgram/nova-3"},
    )


def test_transcript_times_point_at_the_same_moment_in_the_trimmed_recording(
    answered_call, tmp_path
):
    call_dir = tmp_path / "01-refill-request"

    save_call(call_dir, answered_call)

    transcript = (call_dir / "transcript.txt").read_text()
    assert "[0:01] AGENT: Thank you for calling." in transcript
    assert "[0:02] PATIENT: Hi, I need a refill." in transcript

    samples, channels = read_ogg(call_dir / "recording.ogg")
    assert channels == 1
    assert rms(samples, 0.0, 0.9) < AUDIBLE  # the last half second of ringing, then a pause
    assert rms(samples, 1.1, 1.9) > AUDIBLE  # the clinic, one second in
    assert rms(samples, 2.1, 2.9) > AUDIBLE  # the patient, two seconds in


def test_ringing_is_trimmed_from_the_recording(answered_call, tmp_path):
    call_dir = tmp_path / "01-refill-request"

    save_call(call_dir, answered_call)

    samples, _ = read_ogg(call_dir / "recording.ogg")
    # Eight seconds were recorded; five of the five and a half spent ringing are dropped.
    assert samples.shape[1] / RATE == pytest.approx(3.0, abs=0.1)


def test_the_summary_file_records_how_the_call_went(answered_call, tmp_path):
    call_dir = tmp_path / "01-refill-request"

    summary = save_call(call_dir, answered_call)

    saved = json.loads((call_dir / "call.json").read_text())
    assert saved == summary
    assert saved["status"] == "completed"
    assert saved["scenario"] == "refill-request"
    assert saved["duration_seconds"] == pytest.approx(3.0, abs=0.1)
    assert saved["close_reason"] == "user_initiated"
    assert saved["models"] == {"stt": "deepgram/nova-3"}
    assert [(turn["speaker"], turn["at"]) for turn in saved["turns"]] == [
        ("AGENT", "0:01"),
        ("PATIENT", "0:02"),
    ]


def test_a_call_that_never_connected_is_saved_as_failed_with_the_reason(tmp_path):
    call_dir = tmp_path / "01-refill-request"
    record = CallRecord(
        scenario=SCENARIO,
        history=[],
        recording=None,
        recording_started_at=None,
        answered_at=None,
        ended_at=1_010.0,
        close_reason="job_shutdown",
        models={},
        error="The call was not answered: 486 Busy Here",
    )

    save_call(call_dir, record)

    saved = json.loads((call_dir / "call.json").read_text())
    assert saved["status"] == "failed"
    assert saved["error"] == "The call was not answered: 486 Busy Here"
    assert not (call_dir / "recording.ogg").exists()
    assert not (call_dir / "transcript.txt").exists()
