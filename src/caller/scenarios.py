"""Patient scenarios: who is calling, what they want, and what to probe."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SCENARIO_FILE = Path(__file__).with_name("scenarios.yaml")

_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_REQUIRED_FIELDS = ("title", "voice", "persona", "goal")


class ScenarioError(ValueError):
    """Raised when the scenario file is malformed."""


@dataclass(frozen=True)
class Persona:
    name: str
    date_of_birth: str
    phone: str
    manner: str


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    voice_id: str
    persona: Persona
    goal: str
    facts: tuple[str, ...] = ()
    probes: tuple[str, ...] = ()
    expect: tuple[str, ...] = ()
    barge_in: bool = False


def parse_scenarios(document: Mapping[str, Any]) -> list[Scenario]:
    """Validate a parsed scenario document and return its scenarios in file order."""
    voices = document.get("voices") or {}
    scenarios: list[Scenario] = []
    seen: set[str] = set()

    for raw in document.get("scenarios") or []:
        scenario_id = str(raw.get("id") or "")
        # The id becomes a folder name, so keep it to lower-case words and hyphens.
        if not _ID_PATTERN.match(scenario_id):
            raise ScenarioError(
                f"Scenario id {scenario_id!r} must be lower-case words joined by hyphens."
            )
        if scenario_id in seen:
            raise ScenarioError(f"Scenario id {scenario_id!r} is used more than once.")
        seen.add(scenario_id)

        for field in _REQUIRED_FIELDS:
            if not raw.get(field):
                raise ScenarioError(f"Scenario {scenario_id!r} is missing {field!r}.")
        if raw["voice"] not in voices:
            raise ScenarioError(
                f"Scenario {scenario_id!r} uses voice {raw['voice']!r}, "
                "which is not defined under 'voices'."
            )
        try:
            persona = Persona(**raw["persona"])
        except TypeError as error:
            raise ScenarioError(f"Scenario {scenario_id!r} has a bad persona: {error}") from error

        scenarios.append(
            Scenario(
                id=scenario_id,
                title=raw["title"],
                voice_id=voices[raw["voice"]],
                persona=persona,
                goal=" ".join(raw["goal"].split()),
                facts=tuple(raw.get("facts") or ()),
                probes=tuple(raw.get("probes") or ()),
                expect=tuple(raw.get("expect") or ()),
                barge_in=bool(raw.get("barge_in", False)),
            )
        )
    return scenarios


def load_scenarios(path: Path = SCENARIO_FILE) -> list[Scenario]:
    """Load and validate the scenario file."""
    with open(path, encoding="utf-8") as file:
        return parse_scenarios(yaml.safe_load(file))


def get_scenario(scenario_id: str) -> Scenario:
    """Return one scenario from the shipped file by id."""
    for scenario in load_scenarios():
        if scenario.id == scenario_id:
            return scenario
    raise ScenarioError(f"No scenario with id {scenario_id!r}.")
