import numpy as np
import pytest
from audio_helpers import RATE, read_ogg, rms, silence, tone, write_stereo_ogg

from caller.audio import mix_to_mono_ogg

AUDIBLE = 0.05  # RMS well above silence and below the mixed tone (about 0.18)


@pytest.fixture
def call_recording(tmp_path):
    """Two seconds: the clinic (left) speaks in the first, the patient (right) in the second."""
    path = tmp_path / "audio.ogg"
    write_stereo_ogg(
        path,
        left=np.concatenate([tone(1.0), silence(1.0)]),
        right=np.concatenate([silence(1.0), tone(1.0)]),
    )
    return path


def test_both_speakers_are_audible_in_the_single_output_channel(call_recording, tmp_path):
    mixed = tmp_path / "recording.ogg"

    mix_to_mono_ogg(call_recording, mixed)

    samples, channels = read_ogg(mixed)
    assert channels == 1
    assert rms(samples, 0.2, 0.8) > AUDIBLE  # the clinic's second
    assert rms(samples, 1.2, 1.8) > AUDIBLE  # the patient's second


def test_the_mix_is_as_long_as_the_original(call_recording, tmp_path):
    mixed = tmp_path / "recording.ogg"

    duration = mix_to_mono_ogg(call_recording, mixed)

    samples, _ = read_ogg(mixed)
    assert samples.shape[1] / RATE == pytest.approx(2.0, abs=0.1)
    assert duration == pytest.approx(2.0, abs=0.1)


def test_ringing_time_at_the_start_can_be_skipped(call_recording, tmp_path):
    mixed = tmp_path / "recording.ogg"

    duration = mix_to_mono_ogg(call_recording, mixed, skip_seconds=1.0)

    samples, _ = read_ogg(mixed)
    assert duration == pytest.approx(1.0, abs=0.1)
    assert samples.shape[1] / RATE == pytest.approx(1.0, abs=0.1)
    # What is left is the patient's second, now at the very start of the file.
    assert rms(samples, 0.2, 0.8) > AUDIBLE
