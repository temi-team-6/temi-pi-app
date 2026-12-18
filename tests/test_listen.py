from __future__ import annotations

import array
import io
import math
import wave

from temi_pi.listen import END_FRAMES, FRAME_BYTES, MAX_FRAMES, PRE_ROLL_FRAMES, Segmenter, to_wav
from temi_pi.speech import RATE

SAMPLES_PER_FRAME = FRAME_BYTES // 2


def voice(frames: int) -> list[bytes]:
    out = []
    for f in range(frames):
        samples = array.array("h", (int(3000 * math.sin(2 * math.pi * 440 * (f * SAMPLES_PER_FRAME + i) / RATE))
                                    for i in range(SAMPLES_PER_FRAME)))
        out.append(samples.tobytes())
    return out


def silence(frames: int) -> list[bytes]:
    return [bytes(FRAME_BYTES)] * frames


def utterances(frames: list[bytes]) -> list[bytes]:
    segmenter = Segmenter()
    return [pcm for frame in frames if (pcm := segmenter.feed(frame)) is not None]


def test_one_second_of_speech_becomes_one_utterance_with_the_lead_in_kept() -> None:
    found = utterances(silence(50) + voice(50) + silence(60))

    assert len(found) == 1
    frames = len(found[0]) // FRAME_BYTES
    assert frames == PRE_ROLL_FRAMES + (50 - 5) + END_FRAMES


def test_a_short_click_is_not_sent() -> None:
    assert utterances(silence(50) + voice(8) + silence(60)) == []


def test_two_phrases_with_a_long_pause_are_two_utterances() -> None:
    assert len(utterances(silence(20) + voice(30) + silence(60) + voice(30) + silence(60))) == 2


def test_a_short_pause_inside_a_sentence_keeps_one_utterance() -> None:
    assert len(utterances(silence(20) + voice(30) + silence(10) + voice(30) + silence(60))) == 1


def test_endless_talking_is_cut_at_the_limit() -> None:
    found = utterances(silence(20) + voice(MAX_FRAMES + 100))

    assert len(found) == 1
    assert len(found[0]) // FRAME_BYTES == MAX_FRAMES


def test_utterance_is_uploaded_as_16khz_mono_wav() -> None:
    pcm = b"".join(voice(10))

    with wave.open(io.BytesIO(to_wav(pcm))) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, RATE)
        assert w.readframes(w.getnframes()) == pcm
