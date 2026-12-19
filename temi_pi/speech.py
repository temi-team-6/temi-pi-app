"""Dual-task recording and upload, adapted from the Pi's existing speech_upload.py.

arecord records in a separate process so pose inference is not slowed down, and the upload
runs in a background thread. The server transcribes and scores the recording.
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("speech")

RATE = 16000
MAX_SECONDS = 40
TAIL_SECONDS = 1.0
DUAL_TASK = frozenset({"animals", "countdown"})
MIC_CHANNELS = 6  # ReSpeaker 6채널 펌웨어: 0번은 칩이 가공한 소리(방향·소음·음량), 1~4번은 마이크 원본, 5번은 재생 소리
KEEP_RECORDINGS = 10
USER_AGENT = "temi-pi-app/0.1"


def upload(server: str, token: str, path: str, audio: bytes) -> None:
    """wav 녹음을 서버에 올린다. 실패해도 측정 프로그램을 멈추지 않도록 기록만 남긴다(두 번까지 시도)."""
    request = urllib.request.Request(
        server + path, data=audio, method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "audio/wav", "User-Agent": USER_AGENT},
    )
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(request, timeout=40) as response:
                log.info("%s -> %s %s", path, response.status, response.read(300).decode(errors="ignore"))
                return
        except urllib.error.HTTPError as e:
            log.warning("%s -> %s %s", path, e.code, e.read(200).decode(errors="ignore"))
            if e.code < 500:
                return
        except (urllib.error.URLError, TimeoutError) as e:
            log.warning("%s connection failed (attempt %s): %s", path, attempt, e)
        time.sleep(1)


def find_mic(configured: str = "") -> str:
    if configured:
        return configured
    try:
        out = subprocess.run(["arecord", "-l"], check=False, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return "default"
    for line in out.splitlines():
        if line.startswith("card ") and ("ReSpeaker" in line or "ArrayUAC" in line or "SEEED" in line.upper()):
            return f"plughw:{line.split()[1].rstrip(':')},0"
    return "default"


class TrialRecorder:
    def __init__(self, server: str, token: str, device: str = "", keep_dir: Path | None = None) -> None:
        """keep_dir가 있으면(DEBUG_VIDEO) 모든 채널을 녹음해 그 폴더에 남기고, 서버에는 0번 채널만 올린다."""
        self.keep_dir = keep_dir
        self.server = server.rstrip("/")
        self.token = token
        self.device = find_mic(device)
        self.enabled = shutil.which("arecord") is not None
        if not self.enabled:
            log.warning("arecord not found, dual-task speech will not be recorded (apt install alsa-utils)")
        self._trial_id: int | None = None
        self._talking = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._path: str | None = None
        log.info("mic device: %s", self.device)

    def prepare(self, trial_id: int, condition: str) -> None:
        self.cancel()
        self._trial_id = trial_id
        self._talking = condition in DUAL_TASK

    def go(self, trial_id: int) -> None:
        if not (self.enabled and self._talking and trial_id == self._trial_id):
            return
        fd, self._path = tempfile.mkstemp(prefix=f"trial{trial_id}_", suffix=".wav")
        os.close(fd)
        channels = MIC_CHANNELS if self.keep_dir is not None else 1
        cmd = ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(RATE), "-c", str(channels),
               "-d", str(MAX_SECONDS), self._path]
        try:
            self._proc = subprocess.Popen(["nice", "-n", "19", *cmd], stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE)
        except OSError as e:
            log.warning("recording failed to start: %s", e)
            self._proc = None

    def finish(self, payload: dict[str, Any]) -> dict[str, Any]:
        trial_id = payload.get("trial_id")
        if self._proc is None or self._path is None or trial_id != self._trial_id:
            return payload
        proc, path = self._proc, self._path
        self._proc = self._path = None
        threading.Thread(target=self._stop_and_upload, args=(proc, path, trial_id), daemon=True).start()
        return {**payload, "speech_upload": True, "word_count": None, "error_count": None}

    def cancel(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait(timeout=3)
        if self._path and os.path.exists(self._path):
            os.remove(self._path)
        self._proc = self._path = None

    def _stop_and_upload(self, proc: subprocess.Popen[bytes], path: str, trial_id: int) -> None:
        try:
            time.sleep(TAIL_SECONDS)
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=3)
            with open(path, "rb") as f:
                audio = f.read()
            if len(audio) <= 44:
                stderr = proc.stderr.read().decode(errors="ignore")[:200] if proc.stderr else ""
                log.warning("trial %s: empty recording (%s)", trial_id, stderr)
                return
            if self.keep_dir is not None:
                self._keep(audio, trial_id)
                audio = first_channel(audio)
            upload(self.server, self.token, f"/api/trials/{trial_id}/speech", audio)
        except Exception:
            log.exception("trial %s: recording upload failed", trial_id)
        finally:
            if os.path.exists(path):
                os.remove(path)


    def _keep(self, audio: bytes, trial_id: int) -> None:
        assert self.keep_dir is not None
        self.keep_dir.mkdir(parents=True, exist_ok=True)
        (self.keep_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_trial{trial_id}_mic{MIC_CHANNELS}ch.wav").write_bytes(audio)
        for old in sorted(self.keep_dir.glob("*_mic*ch.wav"))[:-KEEP_RECORDINGS]:
            old.unlink(missing_ok=True)


def first_channel(audio: bytes) -> bytes:
    """여러 채널 wav에서 0번 채널만 남긴 1채널 wav."""
    with wave.open(io.BytesIO(audio)) as source:
        channels, width, rate = source.getnchannels(), source.getsampwidth(), source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").reshape(-1, channels)
    out = io.BytesIO()
    with wave.open(out, "wb") as mono:
        mono.setnchannels(1)
        mono.setsampwidth(width)
        mono.setframerate(rate)
        mono.writeframes(samples[:, 0].tobytes())
    return out.getvalue()


def mic_test(device: str, seconds: int) -> None:
    mic = find_mic(device)
    path = "mic_test.wav"
    print(f"mic: {mic} ({seconds}s, speak now)")
    subprocess.run(["arecord", "-q", "-D", mic, "-f", "S16_LE", "-r", str(RATE), "-c", "1",
                    "-d", str(seconds), path], check=True)
    with wave.open(path) as w:
        frames = w.readframes(w.getnframes())
    samples = [int.from_bytes(frames[i:i + 2], "little", signed=True) for i in range(0, len(frames), 2)]
    peak = max((abs(s) for s in samples), default=0)
    print(f"{path}: {len(samples) / RATE:.1f}s, peak {peak} / 32767 (below 1000 usually means the wrong device)")
