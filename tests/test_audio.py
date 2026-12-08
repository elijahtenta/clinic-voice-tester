import av
import numpy as np
import pytest

from caller.audio import mix_to_mono_ogg

RATE = 48_000
AUDIBLE = 0.05  # RMS well above silence and below the mixed tone (about 0.18)


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def write_stereo_ogg(path, left: np.ndarray, right: np.ndarray) -> None:
    """Write a stereo Ogg/Opus file the same way LiveKit's session recorder does."""
    with av.open(str(path), mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=RATE, layout="stereo")
        frame = av.AudioFrame.from_ndarray(np.stack([left, right]), format="fltp", layout="stereo")
        frame.sample_rate = RATE
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def read_ogg(path) -> tuple[np.ndarray, int]:
    """Decode a file to (samples shaped [channels, n] as floats, channel count)."""
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        channels = stream.codec_context.layout.nb_channels
        to_planar = av.AudioResampler(format="fltp", layout=stream.codec_context.layout, rate=RATE)
        chunks = [
            out.to_ndarray() for frame in container.decode(stream) for out in to_planar.resample(frame)
        ]
    return np.concatenate(chunks, axis=1), channels


def rms(samples: np.ndarray, start: float, end: float) -> float:
    window = samples[0, int(start * RATE) : int(end * RATE)]
    return float(np.sqrt(np.mean(window**2)))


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
