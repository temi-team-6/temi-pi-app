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
# 칩이 가공한 0번 채널은 마이크를 등지고 몇 m 떨어져 말하는 목소리를 깎아, 키워도 받아 적히지 않았다(검사 160: 0개).
# 원본 1~4번 평균을 이 크기로 맞추면 5개 모두 받아 적혔다. 받아 적기 모델이 작은 소리를 무음으로 버리기 때문이다.
VOICE_RMS_DB = -20.0
KEEP_RECORDINGS = 10
USER_AGENT = "temi-pi-app/0.1"
UPLOAD_TIMEOUT_S = 75.0


def upload(server: str, token: str, path: str, audio: bytes) -> None:
    """wav 녹음을 서버에 올린다. 실패해도 측정 프로그램을 멈추지 않도록 기록만 남긴다.

    한 번만 보낸다: 서버는 응답이 늦어도 받아 적기를 이어 가고, 그사이 판정을 끝내고 다음 걷기로 넘어갈 수 있다.
    같은 녹음을 다시 보내면 이미 끝난 걷기를 다시 받아 적게 된다. UPLOAD_TIMEOUT_S는 서버가 받아 적는 최대 시간보다 길다.
    """
    request = urllib.request.Request(
        server + path, data=audio, method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "audio/wav", "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=UPLOAD_TIMEOUT_S) as response:
            log.info("%s -> %s %s", path, response.status, response.read(300).decode(errors="ignore"))
    except urllib.error.HTTPError as e:
        log.warning("%s -> %s %s", path, e.code, e.read(200).decode(errors="ignore"))
    except (urllib.error.URLError, TimeoutError) as e:
        log.warning("%s upload failed: %s", path, e)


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
        """keep_dir가 있으면(DEBUG_VIDEO) 녹음 원본을 그 폴더에 남긴다."""
        self.keep_dir = keep_dir
        self.server = server.rstrip("/")
        self.token = token
        self.device = find_mic(device)
        self.channels = MIC_CHANNELS if not device and self.device.startswith("plughw:") else 1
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
        cmd = ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(RATE), "-c", str(self.channels),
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
            upload(self.server, self.token, f"/api/trials/{trial_id}/speech", voice_track(audio))
        except Exception:
            log.exception("trial %s: recording upload failed", trial_id)
        finally:
            if os.path.exists(path):
                os.remove(path)


    def _keep(self, audio: bytes, trial_id: int) -> None:
        assert self.keep_dir is not None
        self.keep_dir.mkdir(parents=True, exist_ok=True)
        (self.keep_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_trial{trial_id}_mic{self.channels}ch.wav").write_bytes(audio)
        for old in sorted(self.keep_dir.glob("*_mic*ch.wav"))[:-KEEP_RECORDINGS]:
            old.unlink(missing_ok=True)


def voice_track(audio: bytes) -> bytes:
    """받아 적기에 올릴 1채널 wav. ReSpeaker 6채널이면 원본 마이크 1~4번 평균, 아니면 그 채널.
    평균 크기를 VOICE_RMS_DB로 맞춘다(넘치는 곳은 자른다: 마이크 옆 Temi 소리뿐이다)."""
    with wave.open(io.BytesIO(audio)) as source:
        channels, rate = source.getnchannels(), source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").reshape(-1, channels)
    voice = samples[:, 1:5].mean(axis=1) if channels == MIC_CHANNELS else samples[:, 0].astype(np.float64)
    rms = float(np.sqrt(np.mean(voice**2))) if len(voice) else 0.0
    if rms > 0:
        voice = voice * (10 ** (VOICE_RMS_DB / 20) * 32768 / rms)
    out = io.BytesIO()
    with wave.open(out, "wb") as mono:
        mono.setnchannels(1)
        mono.setsampwidth(2)
        mono.setframerate(rate)
        mono.writeframes(np.clip(voice, -32768, 32767).astype("<i2").tobytes())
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
