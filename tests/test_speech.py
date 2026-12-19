from __future__ import annotations

import io
import wave

import numpy as np

from temi_pi.speech import first_channel


def wav(samples: np.ndarray, channels: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.astype("<i2").tobytes())
    return out.getvalue()


def test_first_channel_keeps_only_channel_zero() -> None:
    frames = np.arange(4 * 6).reshape(4, 6)

    with wave.open(io.BytesIO(first_channel(wav(frames, 6)))) as mono:
        assert (mono.getnchannels(), mono.getframerate()) == (1, 16000)
        assert np.frombuffer(mono.readframes(4), dtype="<i2").tolist() == [0, 6, 12, 18]
