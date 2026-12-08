"""One-time setup: register your SIP provider with LiveKit as an outbound trunk."""

from __future__ import annotations

import os

from livekit import api

REQUIRED = ("SIP_PROVIDER_ADDRESS", "SIP_CALLER_NUMBER", "SIP_AUTH_USERNAME", "SIP_AUTH_PASSWORD")


async def create_outbound_trunk() -> str:
    """Create a LiveKit outbound trunk from the SIP_* variables and return its id."""
    missing = [name for name in REQUIRED if not os.environ.get(name, "").strip()]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}.")

    async with api.LiveKitAPI() as livekit:
        trunk = await livekit.sip.create_sip_outbound_trunk(
            api.CreateSIPOutboundTrunkRequest(
                trunk=api.SIPOutboundTrunkInfo(
                    name="Clinic voice tester",
                    address=os.environ["SIP_PROVIDER_ADDRESS"].strip(),
                    numbers=[os.environ["SIP_CALLER_NUMBER"].strip()],
                    auth_username=os.environ["SIP_AUTH_USERNAME"].strip(),
                    auth_password=os.environ["SIP_AUTH_PASSWORD"].strip(),
                )
            )
        )
    return trunk.sip_trunk_id
