import pytest

from caller.runner import select_scenarios
from caller.scenarios import Persona, Scenario


def scenario(scenario_id: str) -> Scenario:
    return Scenario(
        id=scenario_id,
        title=scenario_id.title(),
        voice_id="voice-id-123",
        persona=Persona(name="A", date_of_birth="B", phone="C", manner="D"),
        goal="G",
    )


ALL = [scenario("scheduling"), scenario("refill"), scenario("hours")]


def test_with_no_ids_every_scenario_is_selected_and_numbered_from_one():
    selected = select_scenarios(ALL, [])

    assert [(number, s.id) for number, s in selected] == [
        (1, "scheduling"),
        (2, "refill"),
        (3, "hours"),
    ]


def test_a_chosen_scenario_keeps_its_number_from_the_full_list():
    selected = select_scenarios(ALL, ["hours"])

    # Re-running one call must overwrite that call's folder, not create "01-hours".
    assert [(number, s.id) for number, s in selected] == [(3, "hours")]


def test_an_unknown_scenario_id_is_reported_with_the_valid_ones():
    with pytest.raises(ValueError, match="billing.*scheduling, refill, hours"):
        select_scenarios(ALL, ["refill", "billing"])
