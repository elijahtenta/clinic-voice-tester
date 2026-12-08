# Clinic voice tester

A voice bot that phones a clinic's AI phone agent as a simulated patient. It
records and transcribes each call, then reviews the transcripts and drafts a
list of the agent's bugs.

The bot is built in Python on [LiveKit Agents](https://docs.livekit.io/agents/)
in pipeline mode: separate speech-to-text, LLM and text-to-speech stages. It
can dial one number only, the test line `+1-805-439-8008`.

For how the system works and why, see [ARCHITECTURE.md](ARCHITECTURE.md). For
the issues found, see [BUG_REPORT.md](BUG_REPORT.md).

## Before you begin

You need:

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs
  Python 3.13 and the dependencies for you.
- A [LiveKit Cloud](https://cloud.livekit.io/) project. The free Build plan
  works. The project's API key also covers speech-to-text, the LLM and
  text-to-speech through LiveKit Inference.
- A SIP trunking provider that can place outbound US calls. These steps use
  Twilio Elastic SIP Trunking on a paid account. A Twilio trial account can
  call only numbers that you have verified, so it cannot reach the test line.

## Setting up

1. Install the dependencies:

   ```sh
   uv sync
   ```

2. Create your environment file, then add your LiveKit URL, API key and API
   secret to it:

   ```sh
   cp .env.example .env
   ```

3. Prepare the phone trunk in the [Twilio console](https://console.twilio.com/):

   1. Choose the caller ID: a number you buy from Twilio, or your own phone
      number added under **Verified Caller IDs**. The number you signed up
      with is verified already.
   2. Create an Elastic SIP trunk.
   3. On the trunk's **Termination** tab, set a termination SIP URI such as
      `my-trunk.pstn.twilio.com`.
   4. On the same tab, add a credential list with a username and password.
   5. Copy the termination URI, phone number, username and password into the
      `SIP_*` variables in `.env`.

4. Register the trunk with LiveKit:

   ```sh
   uv run caller setup-trunk
   ```

   The command prints a trunk id. Add it to `.env` as `SIP_OUTBOUND_TRUNK_ID`.

## Placing the calls

To run every scenario and review the results, use one command:

```sh
uv run caller run
```

The command starts the agent worker, places one call per scenario in turn,
waits for each call to end, and then reviews all the transcripts. Fifteen
calls take about 45 minutes.

To run only some scenarios, name them:

```sh
uv run caller run weekend-appointment refill-routine
```

Other commands:

| Command | What it does |
| --- | --- |
| `uv run caller list` | Lists the scenario ids. |
| `uv run caller review` | Reviews the saved calls again without calling. |
| `uv run caller run --no-review` | Places the calls and skips the review. |
| `uv run caller run --out scratch` | Saves to `scratch/` instead of `calls/`. |

## Reading the results

Each call gets its own folder under `calls/`, numbered by scenario:

```text
calls/
  08-weekend-appointment/
    recording.ogg     both sides of the call, mono
    transcript.txt    one line per turn, stamped with the time in the recording
    call.json         outcome, duration and the turns as data
    review.json       the reviewer's findings for this call
  REVIEW.md           all findings, most severe first (generated draft)
```

`REVIEW.md` is written by an LLM from the transcripts. `BUG_REPORT.md` is the
checked version: each entry was confirmed against the recording.

In a transcript, `AGENT` is the clinic's phone agent and `PATIENT` is this bot.

## Changing the scenarios

The scenarios are in [`src/caller/scenarios.yaml`](src/caller/scenarios.yaml).
Each one gives the caller a persona, a goal, facts to reveal when asked, and a
list of things to try. The `expect` notes are shown only to the reviewer, never
to the caller.

## Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `LIVEKIT_URL` | Yes | Your LiveKit project URL. |
| `LIVEKIT_API_KEY` | Yes | LiveKit API key. |
| `LIVEKIT_API_SECRET` | Yes | LiveKit API secret. |
| `SIP_OUTBOUND_TRUNK_ID` | Yes | The LiveKit outbound trunk to dial through. |
| `SIP_PROVIDER_ADDRESS` | For `setup-trunk` | The provider's termination address. |
| `SIP_CALLER_NUMBER` | For `setup-trunk` | The caller ID: a number you own or have verified at the provider, in E.164 form. |
| `SIP_AUTH_USERNAME` | For `setup-trunk` | Credential list username. |
| `SIP_AUTH_PASSWORD` | For `setup-trunk` | Credential list password. |
| `STT_MODEL` | No | Speech-to-text model. Default: `deepgram/nova-3`. |
| `LLM_MODEL` | No | The caller's LLM. Default: `openai/gpt-5.4-mini`. |
| `TTS_MODEL` | No | Text-to-speech model. Default: `cartesia/sonic-3`. |
| `REVIEW_MODEL` | No | The reviewer's LLM. Default: `openai/gpt-5.4`. |

## Running the tests

```sh
uv run pytest
```

The tests cover the parts that need no phone call: the dial lock, scenario
loading, transcripts, audio mix-down and review parsing.

## Project layout

```text
src/caller/
  agent.py        the LiveKit worker: dials, talks as the patient, hangs up
  persona.py      the caller's system prompt
  scenarios.yaml  the patient scenarios
  scenarios.py    loads and validates the scenarios
  config.py       settings and the single-number dial lock
  artifacts.py    saves a call's recording, transcript and summary
  transcript.py   timestamped transcript from the session history
  audio.py        mixes the stereo recording down to mono
  review.py       LLM review of transcripts and the findings report
  runner.py       starts the worker and places the calls one by one
  trunk.py        one-time LiveKit outbound trunk setup
  cli.py          the `caller` command
```
