"""Relays the LED button pad game (arduino/whack_a_mole) between the server and an Arduino Uno.

The board runs a game by itself and times each reaction in ms; the Pi only starts or stops it, collects
the per-round RESULT lines and reports game.completed, or game.failed when the board is missing, does
not answer, reports an error, disconnects or runs too long. One reader thread owns the serial port.
"""

from __future__ import annotations

import glob
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

log = logging.getLogger("arduino")

BAUD = 9600
BOOT_S = 2.5
REOPEN_S = 2.0
START_TIMEOUT_S = 5.0
GAME_TIMEOUT_S = 180.0

Report = Callable[[str, dict[str, Any]], None]


class Port(Protocol):
    def readline(self) -> bytes: ...
    def write(self, data: bytes, /) -> int | None: ...
    def reset_input_buffer(self) -> None: ...
    def close(self) -> None: ...


def find_port(configured: str = "") -> str | None:
    if configured:
        return configured
    found = sorted(glob.glob("/dev/serial/by-id/*Arduino*")) or sorted(glob.glob("/dev/ttyACM*"))
    return found[0] if found else None


def open_serial(path: str) -> Port:
    import serial

    port = serial.Serial(path, BAUD, timeout=0.3)
    time.sleep(BOOT_S)  # 포트를 열면 Uno가 리셋된다. 부팅 메시지를 기다렸다 버린다.
    port.reset_input_buffer()
    return port


class PadGame:
    def __init__(self, game_id: int) -> None:
        self.game_id = game_id
        self.started = False
        self.level: int | None = None
        self.limit_ms: float | None = None
        self.rt_ms: list[float] = []
        self.correct: list[bool] = []
        self.rounds: list[dict[str, Any]] = []
        self.early: list[dict[str, Any]] = []
        self.summary: str | None = None

    def feed(self, line: str) -> tuple[str, Any] | None:
        """Takes one line from the board. Returns ("completed", payload), ("failed", reason), ("aborted", None)."""
        kind, _, rest = line.partition(",")
        fields = rest.split(",") if rest else []
        try:
            match kind:
                case "GAME_START":
                    self.started = True
                case "CONFIG":
                    self.level, self.limit_ms = int(fields[0]), float(fields[1])
                case "RESULT":
                    number, target, pressed, result, ms = fields
                    reaction = int(ms)
                    self.rt_ms.append(float(reaction) if reaction >= 0 else (self.limit_ms or 0.0))
                    self.correct.append(result == "CORRECT")
                    self.rounds.append({"round": int(number), "target": int(target), "pressed": int(pressed),
                                        "result": result, "reaction_ms": reaction})
                case "EARLY":
                    number, pressed, ms = fields
                    self.early.append({"round": int(number), "pressed": int(pressed), "reaction_ms": int(ms)})
                case "SUMMARY":
                    self.summary = rest
                case "GAME_OVER":
                    if not self.rt_ms:
                        return "failed", "game over without any round"
                    return "completed", self.payload()
                case "ERROR" | "BUSY":
                    return "failed", line
                case "ABORTED":
                    return "aborted", None
        except ValueError:
            log.warning("ignored malformed line from the button pad: %s", line)
        return None

    def payload(self) -> dict[str, Any]:
        return {"game_id": self.game_id, "rt_ms": self.rt_ms, "correct": self.correct,
                "raw": {"level": self.level, "limit_ms": self.limit_ms, "rounds": self.rounds,
                        "early": self.early, "summary": self.summary}}


class ArduinoPad:
    def __init__(self, path: str | None, report: Report, *, opener: Callable[[str], Port] = open_serial,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._path = path
        self._report = report
        self._opener = opener
        self._clock = clock
        self._port: Port | None = None
        self._game: PadGame | None = None
        self._started_at = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self) -> None:
        if self._path is None:
            log.warning("no Arduino found: whack-a-mole games will be reported as failed")
            return
        threading.Thread(target=self._run, name="arduino", daemon=True).start()

    def close(self) -> None:
        self._stop.set()

    def begin(self, game_id: int, level: int) -> None:
        with self._lock:
            if self._game is not None:
                self._fail(f"replaced by game {game_id}")
            port = self._port
            if port is None:
                self._report("game.failed", {"game_id": game_id, "reason": "button pad not connected"})
                return
            self._game = PadGame(game_id)
            self._started_at = self._clock()
            try:
                port.write(f"START,{level}\n".encode())
            except OSError as e:
                self._fail(f"button pad write failed: {e}")
                return
        log.info("game %s: started on the button pad (level %s)", game_id, level)

    def abort(self) -> None:
        with self._lock:
            game, self._game = self._game, None
            if self._port is not None:
                try:
                    self._port.write(b"ABORT\n")
                except OSError:
                    pass
        if game is not None:
            log.info("game %s aborted by the server", game.game_id)

    def handle_line(self, line: str) -> None:
        with self._lock:
            game = self._game
            if game is None:
                return
            outcome = game.feed(line)
            if outcome is None:
                return
            kind, value = outcome
            self._game = None
        if kind == "completed":
            log.info("game %s: %d rounds, %d correct", game.game_id, len(game.rt_ms), sum(game.correct))
            self._report("game.completed", value)
        elif kind == "failed":
            log.warning("game %s failed: %s", game.game_id, value)
            self._report("game.failed", {"game_id": game.game_id, "reason": str(value)})

    def check_time(self) -> None:
        with self._lock:
            game = self._game
            if game is None:
                return
            waited = self._clock() - self._started_at
            if not game.started and waited > START_TIMEOUT_S:
                self._fail("button pad did not start the game")
            elif waited > GAME_TIMEOUT_S:
                self._fail("button pad game took too long")
                if self._port is not None:
                    try:
                        self._port.write(b"ABORT\n")
                    except OSError:
                        pass

    def _fail(self, reason: str) -> None:
        game, self._game = self._game, None
        if game is not None:
            log.warning("game %s failed: %s", game.game_id, reason)
            self._report("game.failed", {"game_id": game.game_id, "reason": reason})

    def _run(self) -> None:
        assert self._path is not None
        while not self._stop.is_set():
            try:
                port = self._opener(self._path)
            except OSError as e:
                log.warning("button pad %s not available: %s", self._path, e)
                self._stop.wait(REOPEN_S)
                continue
            log.info("button pad connected on %s", self._path)
            with self._lock:
                self._port = port
            try:
                while not self._stop.is_set():
                    line = port.readline().decode(errors="replace").strip()
                    if line:
                        self.handle_line(line)
                    self.check_time()
            except OSError as e:
                log.warning("button pad disconnected: %s", e)
            finally:
                with self._lock:
                    self._port = None
                    self._fail("button pad disconnected")
                port.close()
            self._stop.wait(REOPEN_S)
