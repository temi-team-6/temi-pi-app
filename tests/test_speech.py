from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from temi_pi.speech import VOICE_RMS_DB, voice_track


def wav(samples: np.ndarray, channels: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.astype("<i2").tobytes())
    return out.getvalue()


def read(audio: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(audio)) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 16000)
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)


def level_db(v: np.ndarray) -> float:
    return 20 * float(np.log10(np.sqrt(np.mean(v**2)) / 32768))


def test_respeaker_voice_is_the_raw_mics_average_brought_to_a_fixed_level() -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(0, 30, 16000)
    frames = np.zeros((16000, 6))
    frames[:, 0] = 9000  # 칩이 가공한 채널은 쓰지 않는다
    frames[:, 1:5] = raw[:, None]

    voice = read(voice_track(wav(frames, 6)))

    assert level_db(voice) == pytest.approx(VOICE_RMS_DB, abs=0.5)
    assert np.corrcoef(voice, raw)[0, 1] > 0.99


def test_a_one_channel_mic_is_only_brought_to_the_level() -> None:
    quiet = np.random.default_rng(1).normal(0, 20, 8000)

    assert level_db(read(voice_track(wav(quiet, 1)))) == pytest.approx(VOICE_RMS_DB, abs=0.5)
