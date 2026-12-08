import pytest

from caller.transcript import Turn, format_clock, render_transcript, turns_from_history

RECORDING_START = 1_000.0


def message(role, text, *, started=None, created=0.0, interrupted=False):
    """A chat item shaped like LiveKit's ``ChatContext.to_dict()`` output."""
    metrics = {} if started is None else {"started_speaking_at": started}
    return {
        "id": "item_x",
        "type": "message",
        "role": role,
        "content": [text],
        "interrupted": interrupted,
        "extra": {},
        "metrics": metrics,
        "created_at": created,
    }


def test_the_clinic_is_labelled_agent_and_the_bot_patient_with_times_from_recording_start():
    history = [
        message("user", "Thank you for calling.", started=1_001.5),
        message("assistant", "Hi, I'd like to book a visit.", started=1_006.0),
    ]

    assert turns_from_history(history, RECORDING_START) == [
        Turn(speaker="AGENT", start=1.5, text="Thank you for calling."),
        Turn(speaker="PATIENT", start=6.0, text="Hi, I'd like to book a visit."),
    ]


def test_a_turn_without_a_speaking_time_falls_back_to_when_it_was_logged():
    history = [message("user", "One moment.", created=1_042.0)]

    [turn] = turns_from_history(history, RECORDING_START)

    assert turn.start == 42.0


def test_items_that_were_never_spoken_are_left_out():
    history = [
        {"id": "a", "type": "message", "role": "system", "content": ["You are a patient."],
         "interrupted": False, "extra": {}, "metrics": {}, "created_at": 1_000.0},
        {"id": "b", "type": "function_call", "call_id": "c1", "name": "end_call",
         "arguments": "{}", "created_at": 1_050.0},
        message("assistant", "   ", started=1_010.0),
        message("user", "Goodbye.", started=1_055.0),
    ]

    assert turns_from_history(history, RECORDING_START) == [
        Turn(speaker="AGENT", start=55.0, text="Goodbye.")
    ]


def test_turns_are_ordered_by_when_they_started_not_by_when_they_were_logged():
    history = [
        message("assistant", "Sorry, go ahead.", started=1_020.0),
        message("user", "Let me check that for you.", started=1_012.0),
    ]

    turns = turns_from_history(history, RECORDING_START)

    assert [turn.text for turn in turns] == ["Let me check that for you.", "Sorry, go ahead."]


def test_speech_from_before_the_recording_starts_is_stamped_zero_not_negative():
    history = [message("user", "Hello?", started=999.2)]

    [turn] = turns_from_history(history, RECORDING_START)

    assert turn.start == 0.0


def test_an_interrupted_turn_keeps_its_flag():
    history = [message("assistant", "I was hoping to", started=1_003.0, interrupted=True)]

    [turn] = turns_from_history(history, RECORDING_START)

    assert turn.interrupted is True


@pytest.mark.parametrize(
    ("seconds", "clock"),
    [(0, "0:00"), (9.4, "0:09"), (59.9, "0:59"), (83, "1:23"), (600, "10:00")],
)
def test_clock_times_are_minutes_and_two_digit_seconds(seconds, clock):
    assert format_clock(seconds) == clock


def test_the_rendered_transcript_has_a_header_and_one_stamped_line_per_turn():
    turns = [
        Turn(speaker="AGENT", start=1.5, text="Thank you for calling."),
        Turn(speaker="PATIENT", start=83.0, text="I was hoping to", interrupted=True),
    ]

    text = render_transcript(turns, header=["Scenario: refill-request", "Duration: 1:30"])

    assert text == (
        "Scenario: refill-request\n"
        "Duration: 1:30\n"
        "\n"
        "[0:01] AGENT: Thank you for calling.\n"
        "[1:23] PATIENT: I was hoping to -- [cut off]\n"
    )
