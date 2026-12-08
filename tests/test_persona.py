import datetime

from caller.persona import build_instructions
from caller.scenarios import Persona, Scenario

SCENARIO = Scenario(
    id="refill-request",
    title="Refill of a regular prescription",
    voice_id="voice-id-123",
    persona=Persona(
        name="Dana Whitfield",
        date_of_birth="July 2, 1968",
        phone="415-555-0188",
        manner="Calm and methodical.",
    ),
    goal="Request a refill of lisinopril 10 milligrams.",
    facts=("Pharmacy: Walgreens on Main Street",),
    probes=("Ask when the refill will be ready to pick up.",),
    expect=("Says the request goes to a provider for approval.",),
)
TODAY = datetime.date(2026, 12, 8)


def test_the_caller_is_told_who_they_are_and_why_they_are_calling():
    instructions = build_instructions(SCENARIO, TODAY)

    for detail in (
        "Dana Whitfield",
        "July 2, 1968",
        "415-555-0188",
        "Calm and methodical.",
        "Request a refill of lisinopril 10 milligrams.",
        "Pharmacy: Walgreens on Main Street",
        "Ask when the refill will be ready to pick up.",
    ):
        assert detail in instructions


def test_the_reviewers_answer_key_is_never_shown_to_the_caller():
    instructions = build_instructions(SCENARIO, TODAY)

    assert "Says the request goes to a provider for approval." not in instructions


def test_the_caller_knows_todays_date_and_weekday_for_relative_dates():
    instructions = build_instructions(SCENARIO, TODAY)

    assert "Tuesday, December 8, 2026" in instructions
