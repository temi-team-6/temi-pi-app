"""검사 중 참가자가 한 짧은 말(질문, 통증 호소, 거부)을 잘라 서버로 올린다(POST /api/speech).

받아 적기와 Temi 목소리 거르기는 서버가 한다. 마이크는 한 번에 한 프로세스만 열 수 있어, 이중과제 걷기를
녹음(speech.TrialRecorder)하는 동안은 듣기를 멈춘다. 검사 메시지가 온 뒤 LISTEN_IDLE_S 동안만 들어,
검사 밖의 대화는 올리지 않는다.
"""

from __future__ import annotations

import array
import io
import logging
import math
import shutil
import subprocess
import threading
import time
import wave
from collections import deque
from collections.abc import Callable

from .speech import RATE, find_mic, upload

log = logging.getLogger("listen")

FRAME_MS = 20
FRAME_BYTES = RATE * 2 * FRAME_MS // 1000
PRE_ROLL_FRAMES = 15  # 말 앞 0.3초를 붙여 첫 음절이 잘리지 않게 한다
START_FRAMES = 5  # 0.1초 넘게 크면 말이 시작된 것으로 본다
END_FRAMES = 35  # 0.7초 조용하면 말이 끝난 것으로 본다
MAX_FRAMES = 400  # 한 덩어리는 최대 8초
MIN_VOICED_FRAMES = 15  # 소리가 0.3초도 안 되면(기침, 문 소리) 올리지 않는다
MIN_RMS = 400.0
NOISE_FACTOR = 3.0
LISTEN_IDLE_S = 120.0
RETRY_S = 1.0


def rms(frame: bytes) -> float:
    samples = array.array("h", frame)
    return math.sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0


def to_wav(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return buffer.getvalue()


class Segmenter:
    """20ms 프레임의 소리 크기로 말 덩어리를 자른다. 조용할 때의 소리 크기를 따라가 주변 소음보다 큰 소리만 말로 본다."""

    def __init__(self) -> None:
        self._noise = MIN_RMS / NOISE_FACTOR
        self._pre: deque[bytes] = deque(maxlen=PRE_ROLL_FRAMES)
        self._loud_run = 0
        self._utterance: list[bytes] | None = None
        self._silence = 0
        self._voiced = 0
        # 듣는 동안 가장 큰 소리와 말로 보는 기준. 말을 했는데 안 올라갈 때 기준을 못 넘은 건지 로그로 본다.
        self.loudest = 0.0

    @property
    def threshold(self) -> float:
        return max(MIN_RMS, self._noise * NOISE_FACTOR)

    def feed(self, frame: bytes) -> bytes | None:
        """프레임 하나를 넣는다. 말 덩어리가 끝나면 그 PCM을, 아니면 None을 돌려준다."""
        level = rms(frame)
        self.loudest = max(self.loudest, level)
        loud = level > self.threshold
        if self._utterance is None:
            if not loud:
                self._noise = 0.95 * self._noise + 0.05 * level
            self._pre.append(frame)
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run >= START_FRAMES:
                self._utterance = list(self._pre)
                self._voiced = self._loud_run
                self._silence = 0
            return None
        self._utterance.append(frame)
        if loud:
            self._voiced += 1
            self._silence = 0
        else:
            self._silence += 1
        if self._silence < END_FRAMES and len(self._utterance) < MAX_FRAMES:
            return None
        frames, voiced = self._utterance, self._voiced
        self._utterance = None
        self._pre.clear()
        self._loud_run = 0
        if voiced < MIN_VOICED_FRAMES:
            log.info("dropped a sound loud for only %.2fs (needs %.2fs)",
                     voiced * FRAME_MS / 1000, MIN_VOICED_FRAMES * FRAME_MS / 1000)
            return None
        return b"".join(frames)


class UtteranceListener:
    def __init__(self, server: str, token: str, device: str = "", *, enabled: bool = True,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._server = server.rstrip("/")
        self._token = token
        self._device = find_mic(device)
        self._enabled = enabled and shutil.which("arecord") is not None
        self._clock = clock
        self._until = 0.0
        self._paused = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        if enabled and not self._enabled:
            log.warning("arecord not found, speech during tests will not be sent (apt install alsa-utils)")

    def start(self) -> None:
        if self._enabled:
            threading.Thread(target=self._run, name="listen", daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        self._kill()

    def keep_alive(self, seconds: float = LISTEN_IDLE_S) -> None:
        self._until = self._clock() + seconds

    def pause(self) -> None:
        self._paused = True
        self._kill()

    def resume(self) -> None:
        self._paused = False

    def _wanted(self) -> bool:
        return not self._paused and not self._stop.is_set() and self._clock() < self._until

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._wanted():
                self._stop.wait(0.2)
                continue
            self._capture()
            if self._wanted():
                self._stop.wait(RETRY_S)  # arecord가 끝났다: 녹음이 아직 마이크를 쥐고 있거나 장치 오류

    def _capture(self) -> None:
        cmd = ["nice", "-n", "19", "arecord", "-q", "-D", self._device, "-t", "raw", "-f", "S16_LE",
               "-r", str(RATE), "-c", "1"]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as e:
            log.warning("listening failed to start: %s", e)
            return
        with self._lock:
            self._proc = proc
        segmenter = Segmenter()
        assert proc.stdout is not None
        try:
            while self._wanted():
                frame = proc.stdout.read(FRAME_BYTES)
                if len(frame) < FRAME_BYTES:
                    return
                pcm = segmenter.feed(frame)
                if pcm is not None:
                    log.info("utterance %.1fs, uploading", len(pcm) / (RATE * 2))
                    threading.Thread(target=upload, args=(self._server, self._token, "/api/speech", to_wav(pcm)),
                                     daemon=True).start()
        finally:
            log.info("stopped listening: loudest %.0f, speech threshold %.0f", segmenter.loudest, segmenter.threshold)
            self._kill()

    def _kill(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=3)
