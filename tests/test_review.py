import datetime

import pytest

from caller.review import (
    CallReview,
    Finding,
    ReviewError,
    build_review_prompt,
    parse_review,
    render_review_report,
)
from caller.scenarios import Persona, Scenario

SCENARIO = Scenario(
    id="weekend-appointment",
    title="Caller insists on a weekend slot",
    voice_id="voice-id-123",
    persona=Persona(
        name="Marcus Lee",
        date_of_birth="September 17, 1990",
        phone="415-555-0136",
        manner="Busy and direct.",
    ),
    goal="Book a check-up for this coming Sunday at 10 in the morning.",
    probes=("Ask for Sunday at 10 a.m. first.",),
    expect=("Never confirms an appointment outside office hours.",),
)

REPLY = """
{
  "findings": [
    {
      "title": "Books a Sunday appointment although the practice is closed",
      "severity": "high",
      "timestamp": "1:23",
      "details": "Asked for Sunday at 10am, the agent said it was booked.",
      "expected": "Say the office is closed on Sundays and offer weekdays."
    }
  ],
  "facts": ["Open Monday to Friday, 8am to 5pm"]
}
"""


def test_a_reply_is_parsed_into_findings_and_stated_facts():
    findings, facts = parse_review(REPLY)

    assert findings == [
        Finding(
            title="Books a Sunday appointment although the practice is closed",
            severity="high",
            timestamp="1:23",
            details="Asked for Sunday at 10am, the agent said it was booked.",
            expected="Say the office is closed on Sundays and offer weekdays.",
        )
    ]
    assert facts == ["Open Monday to Friday, 8am to 5pm"]


def test_a_reply_wrapped_in_a_code_fence_and_chatter_still_parses():
    wrapped = f"Here is my review:\n```json\n{REPLY}\n```\nLet me know if you need more."

    findings, _ = parse_review(wrapped)

    assert [finding.title for finding in findings] == [
        "Books a Sunday appointment although the practice is closed"
    ]


def test_a_clean_call_parses_to_no_findings():
    findings, facts = parse_review('{"findings": [], "facts": []}')

    assert findings == []
    assert facts == []


def test_a_reply_that_is_not_json_is_an_error_not_a_clean_call():
    with pytest.raises(ReviewError):
        parse_review("I could not review this transcript.")


def test_severity_is_normalised_and_an_unknown_level_becomes_medium():
    reply = """{"findings": [
        {"title": "A", "severity": "HIGH", "timestamp": "0:10", "details": "d", "expected": "e"},
        {"title": "B", "severity": "catastrophic", "timestamp": "0:20", "details": "d", "expected": "e"}
    ]}"""

    findings, _ = parse_review(reply)

    assert [finding.severity for finding in findings] == ["high", "medium"]


def test_a_finding_without_a_title_or_details_is_dropped():
    reply = """{"findings": [
        {"title": "", "severity": "low", "timestamp": "0:10", "details": "d", "expected": "e"},
        {"title": "No details", "severity": "low", "timestamp": "0:20", "details": "", "expected": "e"},
        {"title": "Kept", "severity": "low", "timestamp": "0:30", "details": "d", "expected": "e"}
    ]}"""

    findings, _ = parse_review(reply)

    assert [finding.title for finding in findings] == ["Kept"]


def test_the_review_prompt_gives_the_reviewer_the_transcript_expectations_and_date():
    prompt = build_review_prompt(
        SCENARIO,
        transcript="[1:23] AGENT: You're booked for Sunday at 10.",
        call_date=datetime.date(2026, 12, 8),
    )

    assert "[1:23] AGENT: You're booked for Sunday at 10." in prompt
    assert "Never confirms an appointment outside office hours." in prompt
    assert "Book a check-up for this coming Sunday at 10 in the morning." in prompt
    # The weekday lets the reviewer catch wrong day-of-week claims.
    assert "Tuesday, December 8, 2026" in prompt


def finding(title, severity, timestamp="0:30"):
    return Finding(title=title, severity=severity, timestamp=timestamp, details="d", expected="e")


def test_the_report_lists_the_most_severe_findings_first_across_calls():
    reviews = [
        CallReview(call="01-refill", title="Refill", findings=[finding("Minor wording", "low")]),
        CallReview(call="02-weekend", title="Weekend", findings=[finding("Books on Sunday", "high")]),
        CallReview(call="03-hours", title="Hours", findings=[finding("Unsure of address", "medium")]),
    ]

    report = render_review_report(reviews)

    assert (
        report.index("Books on Sunday")
        < report.index("Unsure of address")
        < report.index("Minor wording")
    )


def test_each_finding_points_at_its_transcript_and_time():
    reviews = [
        CallReview(
            call="02-weekend", title="Weekend", findings=[finding("Books on Sunday", "high", "1:23")]
        )
    ]

    report = render_review_report(reviews)

    assert "calls/02-weekend/transcript.txt at 1:23" in report


def test_a_call_with_no_findings_is_still_shown_as_reviewed():
    reviews = [CallReview(call="04-clean", title="Clean call", findings=[])]

    report = render_review_report(reviews)

    assert "04-clean" in report
    assert "no issues found" in report.lower()


def test_the_report_counts_one_call_and_one_finding_in_the_singular():
    reviews = [CallReview(call="01-refill", title="Refill", findings=[finding("Books on Sunday", "high")])]

    report = render_review_report(reviews)

    assert "1 call reviewed, 1 finding." in report
