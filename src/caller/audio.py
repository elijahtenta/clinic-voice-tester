"""Turn the session recorder's stereo file into the mono recording we deliver."""

from __future__ import annotations

from pathlib import Path

import av

SAMPLE_RATE = 48_000


def mix_to_mono_ogg(source: Path, destination: Path, *, skip_seconds: float = 0.0) -> float:
    """Mix a recording down to one channel and save it as Ogg/Opus.

    LiveKit's recorder puts the clinic on the left channel and our bot on the
    right, which is awkward to listen to on headphones. ``skip_seconds`` drops
    audio from the start, used to remove the time spent ringing. Returns the
    duration written, in seconds.
    """
    to_mono = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    to_skip = round(skip_seconds * SAMPLE_RATE)
    written = 0

    with av.open(str(source)) as original, av.open(str(destination), "w", format="ogg") as mixed:
        encoder = mixed.add_stream("libopus", rate=SAMPLE_RATE, layout="mono")

        # A final ``None`` flushes whatever the resampler is still holding.
        for decoded in [*original.decode(original.streams.audio[0]), None]:
            for frame in to_mono.resample(decoded):
                samples = frame.to_ndarray()  # shape (1, n)
                if to_skip:
                    dropped = min(to_skip, samples.shape[1])
                    samples = samples[:, dropped:]
                    to_skip -= dropped
                if samples.shape[1] == 0:
                    continue

                kept = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
                kept.sample_rate = SAMPLE_RATE
                kept.pts = written
                written += samples.shape[1]
                for packet in encoder.encode(kept):
                    mixed.mux(packet)

        for packet in encoder.encode(None):
            mixed.mux(packet)

    return written / SAMPLE_RATE
