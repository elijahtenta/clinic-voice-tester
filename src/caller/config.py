"""Settings and the lock that restricts dialing to the one permitted number."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

# The only phone number this project is allowed to call.
TARGET_NUMBER = "+18054398008"


class NumberNotAllowed(ValueError):
    """Raised when something tries to dial a number other than the test line."""


class MissingSettings(RuntimeError):
    """Raised when required environment variables are not set."""


@dataclass(frozen=True)
class Settings:
    livekit_url: str
    livekit_api_key: str
    livekit_api_secret: str
    sip_trunk_id: str
    stt_model: str
    llm_model: str
    tts_model: str
    review_model: str


def ensure_allowed(number: str) -> str:
    """Return ``number`` in E.164 form if it is the test line; refuse anything else.

    Every dial goes through this check, so a wrong number in a scenario, an
    environment variable or a code change fails loudly instead of placing a call.
    """
    digits_and_plus = "".join(ch for ch in number if ch.isdigit() or ch == "+")
    if digits_and_plus != TARGET_NUMBER:
        raise NumberNotAllowed(
            f"Refusing to dial {number!r}: this project may only call {TARGET_NUMBER}."
        )
    return TARGET_NUMBER


# Required variable -> Settings field.
_REQUIRED = {
    "LIVEKIT_URL": "livekit_url",
    "LIVEKIT_API_KEY": "livekit_api_key",
    "LIVEKIT_API_SECRET": "livekit_api_secret",
    "SIP_OUTBOUND_TRUNK_ID": "sip_trunk_id",
}

# Optional variable -> (Settings field, default). All are LiveKit Inference model ids.
_MODELS = {
    "STT_MODEL": ("stt_model", "deepgram/nova-3"),
    "LLM_MODEL": ("llm_model", "openai/gpt-5.4-mini"),
    "TTS_MODEL": ("tts_model", "cartesia/sonic-3"),
    "REVIEW_MODEL": ("review_model", "openai/gpt-5.4"),
}


def load_settings(env: Mapping[str, str]) -> Settings:
    """Build Settings from environment variables, naming every missing one at once."""
    missing = [name for name in _REQUIRED if not env.get(name, "").strip()]
    if missing:
        raise MissingSettings(
            "Missing environment variables: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and fill them in."
        )

    values = {field: env[name].strip() for name, field in _REQUIRED.items()}
    for name, (field, default) in _MODELS.items():
        values[field] = env.get(name, "").strip() or default
    return Settings(**values)
