import pytest

from caller.agent import CallJob, turn_handling_for
from caller.scenarios import Persona, Scenario


def scenario(*, barge_in: bool) -> Scenario:
    return Scenario(
        id="follow-up",
        title="Follow-up visit",
        voice_id="voice-id-123",
        persona=Persona(name="Karen", date_of_birth="April 4, 1979", phone="1", manner="Curt."),
        goal="Book a follow-up.",
        barge_in=barge_in,
    )


def test_a_call_job_survives_the_trip_through_dispatch_metadata():
    job = CallJob(scenario_id="refill-routine", call_dir="/tmp/calls/04-refill-routine")

    assert CallJob.from_metadata(job.to_metadata()) == job


@pytest.mark.parametrize("metadata", ["", "not json", '{"scenario_id": "refill-routine"}'])
def test_a_job_dispatched_without_proper_metadata_is_rejected_clearly(metadata):
    with pytest.raises(ValueError, match="metadata"):
        CallJob.from_metadata(metadata)


def test_only_a_barge_in_caller_is_set_up_to_cut_in_on_long_turns():
    polite = turn_handling_for(scenario(barge_in=False))
    impatient = turn_handling_for(scenario(barge_in=True))

    assert "user_turn_limit" not in polite
    assert impatient["user_turn_limit"]["max_duration"] > 0
