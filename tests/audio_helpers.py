"""Helpers for building and inspecting small audio files in tests."""

import av
import numpy as np

RATE = 48_000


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
