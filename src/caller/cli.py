"""Command line: ``caller run`` places the calls and reviews them."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from .config import MissingSettings, load_settings
from .scenarios import load_scenarios


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True))

    parser = argparse.ArgumentParser(
        prog="caller", description="Phone the clinic's test line as simulated patients."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="place the calls, then review them")
    run.add_argument("scenarios", nargs="*", help="scenario ids to run (default: all)")
    run.add_argument("--out", type=Path, default=Path("calls"), help="output folder")
    run.add_argument("--no-review", action="store_true", help="skip the LLM review")

    review = commands.add_parser("review", help="review the calls already saved")
    review.add_argument("--out", type=Path, default=Path("calls"), help="folder with the calls")

    commands.add_parser("list", help="list the scenarios")
    commands.add_parser("setup-trunk", help="create the LiveKit outbound trunk (one time)")

    args = parser.parse_args()
    try:
        asyncio.run(_dispatch(args))
    except (MissingSettings, ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")


async def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "list":
        for number, scenario in enumerate(load_scenarios(), start=1):
            print(f"{number:02d}  {scenario.id:26} {scenario.title}")
        return

    if args.command == "setup-trunk":
        from .trunk import create_outbound_trunk

        trunk_id = await create_outbound_trunk()
        print(f"Created outbound trunk {trunk_id}.")
        print(f"Add this line to .env:  SIP_OUTBOUND_TRUNK_ID={trunk_id}")
        return

    settings = load_settings(os.environ)
    # Imported here so that `caller list` stays fast and needs no LiveKit credentials.
    from .review import review_calls
    from .runner import place_calls, select_scenarios

    if args.command == "run":
        selected = select_scenarios(load_scenarios(), args.scenarios)
        summaries = await place_calls(selected, args.out)
        completed = sum(summary["status"] == "completed" for summary in summaries)
        print(f"\n{completed} of {len(summaries)} calls completed. Files are in {args.out}/.")
        if args.no_review or not completed:
            return

    report = await review_calls(args.out, settings.review_model)
    print(f"Review written to {report}.")
