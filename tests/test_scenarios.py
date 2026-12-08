import copy

import pytest

from caller.scenarios import ScenarioError, load_scenarios, parse_scenarios

VALID = {
    "voices": {"warm": "voice-id-123"},
    "scenarios": [
        {
            "id": "refill-request",
            "title": "Refill of a regular prescription",
            "voice": "warm",
            "persona": {
                "name": "Dana Whitfield",
                "date_of_birth": "July 2, 1968",
                "phone": "415-555-0188",
                "manner": "Calm and polite.",
            },
            "goal": "Get a lisinopril refill sent to the pharmacy.",
            "facts": ["Pharmacy: Walgreens on Main Street"],
            "probes": ["Ask when it will be ready."],
            "expect": ["Confirms the medication and pharmacy."],
        }
    ],
}


def valid_document():
    return copy.deepcopy(VALID)


def test_a_scenario_is_parsed_with_its_voice_resolved_to_an_id():
    [scenario] = parse_scenarios(valid_document())

    assert scenario.id == "refill-request"
    assert scenario.voice_id == "voice-id-123"
    assert scenario.persona.name == "Dana Whitfield"
    assert scenario.persona.date_of_birth == "July 2, 1968"
    assert scenario.goal == "Get a lisinopril refill sent to the pharmacy."
    assert scenario.facts == ("Pharmacy: Walgreens on Main Street",)
    assert scenario.probes == ("Ask when it will be ready.",)
    assert scenario.expect == ("Confirms the medication and pharmacy.",)


def test_a_scenario_does_not_barge_in_unless_it_says_so():
    document = valid_document()
    [quiet] = parse_scenarios(document)

    document["scenarios"][0]["barge_in"] = True
    [interrupting] = parse_scenarios(document)

    assert quiet.barge_in is False
    assert interrupting.barge_in is True


def test_two_scenarios_cannot_share_an_id():
    document = valid_document()
    document["scenarios"].append(copy.deepcopy(document["scenarios"][0]))

    with pytest.raises(ScenarioError, match="refill-request"):
        parse_scenarios(document)


def test_a_voice_that_is_not_defined_is_rejected_by_name():
    document = valid_document()
    document["scenarios"][0]["voice"] = "gravelly"

    with pytest.raises(ScenarioError, match="refill-request.*gravelly"):
        parse_scenarios(document)


@pytest.mark.parametrize("field", ["title", "voice", "persona", "goal"])
def test_a_missing_required_field_is_reported_with_the_scenario(field):
    document = valid_document()
    del document["scenarios"][0][field]

    with pytest.raises(ScenarioError, match=f"refill-request.*{field}"):
        parse_scenarios(document)


@pytest.mark.parametrize("bad_id", ["Refill Request", "../escape", "refill/request", ""])
def test_an_id_that_is_unsafe_as_a_folder_name_is_rejected(bad_id):
    document = valid_document()
    document["scenarios"][0]["id"] = bad_id

    with pytest.raises(ScenarioError):
        parse_scenarios(document)


def test_the_shipped_scenarios_load_and_cover_the_ten_call_minimum():
    scenarios = load_scenarios()

    assert len(scenarios) >= 10
    assert all(scenario.voice_id for scenario in scenarios)
