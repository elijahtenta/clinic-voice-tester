import pytest

from caller.config import (
    TARGET_NUMBER,
    MissingSettings,
    NumberNotAllowed,
    ensure_allowed,
    load_settings,
)

REQUIRED_ENV = {
    "LIVEKIT_URL": "wss://example.livekit.cloud",
    "LIVEKIT_API_KEY": "key",
    "LIVEKIT_API_SECRET": "secret",
    "SIP_OUTBOUND_TRUNK_ID": "ST_abc123",
}


@pytest.mark.parametrize(
    "written",
    ["+18054398008", "+1-805-439-8008", "+1 (805) 439-8008", " +1.805.439.8008 "],
)
def test_test_line_is_allowed_however_it_is_punctuated(written):
    assert ensure_allowed(written) == "+18054398008"


@pytest.mark.parametrize(
    "other",
    [
        "+18054398009",  # one digit off
        "+14155550123",  # a different US number
        "8054398008",  # no country code: not unambiguously the test line
        "+180543980080",  # test line with an extra digit
        "911",
        "",
    ],
)
def test_any_other_number_is_refused(other):
    with pytest.raises(NumberNotAllowed):
        ensure_allowed(other)


def test_the_number_the_bot_dials_passes_its_own_lock():
    assert ensure_allowed(TARGET_NUMBER) == TARGET_NUMBER


def test_settings_are_read_from_the_environment():
    settings = load_settings(REQUIRED_ENV)

    assert settings.livekit_url == "wss://example.livekit.cloud"
    assert settings.sip_trunk_id == "ST_abc123"


def test_missing_settings_are_all_named_in_one_error():
    env = {"LIVEKIT_URL": "wss://example.livekit.cloud", "LIVEKIT_API_KEY": ""}

    with pytest.raises(MissingSettings) as error:
        load_settings(env)

    message = str(error.value)
    assert "LIVEKIT_API_KEY" in message
    assert "LIVEKIT_API_SECRET" in message
    assert "SIP_OUTBOUND_TRUNK_ID" in message
    assert "LIVEKIT_URL" not in message


def test_model_choices_can_be_overridden_from_the_environment():
    settings = load_settings({**REQUIRED_ENV, "LLM_MODEL": "google/gemini-3.5-flash"})

    assert settings.llm_model == "google/gemini-3.5-flash"
