from __future__ import annotations

from typing import Any

from temi_pi.arduino import GAME_TIMEOUT_S, START_TIMEOUT_S, ArduinoPad, PadGame

GAME = [
    "GAME_START", "CONFIG,3,2000,10", "WAIT_RELEASE,MASK,0",
    "ROUND,1,5", "RESULT,1,5,5,CORRECT,412",
    "ROUND,2,2", "EARLY,2,2,40", "RESULT,2,2,3,WRONG,530",
    "ROUND,3,1", "RESULT,3,1,0,MISS,-1",
    "SUMMARY,1,1,1,1,412", "GAME_OVER",
]


class FakePort:
    def __init__(self) -> None:
        self.written: list[bytes] = []

    def readline(self) -> bytes:
        return b""

    def write(self, data: bytes, /) -> int:
        self.written.append(data)
        return len(data)

    def reset_input_buffer(self) -> None:
        pass

    def close(self) -> None:
        pass


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Harness:
    def __init__(self, connected: bool = True) -> None:
        self.reports: list[tuple[str, dict[str, Any]]] = []
        self.clock = FakeClock()
        self.port = FakePort()
        self.pad = ArduinoPad("/dev/ttyACM0", lambda t, p: self.reports.append((t, p)), clock=self.clock)
        if connected:
            self.pad._port = self.port

    def play(self, lines: list[str]) -> None:
        for line in lines:
            self.pad.handle_line(line)


def test_a_finished_game_reports_each_round_with_a_miss_counted_as_the_time_limit() -> None:
    game = PadGame(7)
    outcome = None
    for line in GAME:
        outcome = game.feed(line) or outcome

    assert outcome is not None and outcome[0] == "completed"
    payload = outcome[1]
    assert payload["game_id"] == 7
    assert payload["rt_ms"] == [412.0, 530.0, 2000.0]
    assert payload["correct"] == [True, False, False]
    assert payload["raw"]["rounds"][2]["reaction_ms"] == -1
    assert payload["raw"]["early"] == [{"round": 2, "pressed": 2, "reaction_ms": 40}]


def test_start_sends_the_level_and_the_result_goes_to_the_server() -> None:
    h = Harness()
    h.pad.begin(7, 3)
    h.play(GAME)

    assert h.port.written == [b"START,3\n"]
    assert [t for t, _ in h.reports] == ["game.completed"]
    assert h.reports[0][1]["game_id"] == 7


def test_lines_without_a_game_are_ignored() -> None:
    h = Harness()
    h.play(GAME)

    assert h.reports == []


def test_board_error_is_a_failed_game() -> None:
    h = Harness()
    h.pad.begin(7, 1)
    h.play(["GAME_START", "ERROR,UNSTABLE_BUTTON_INPUT"])

    assert h.reports == [("game.failed", {"game_id": 7, "reason": "ERROR,UNSTABLE_BUTTON_INPUT"})]


def test_no_board_fails_the_game_at_once() -> None:
    h = Harness(connected=False)
    h.pad.begin(7, 1)

    assert h.reports == [("game.failed", {"game_id": 7, "reason": "button pad not connected"})]


def test_a_board_that_never_starts_fails_after_the_start_timeout() -> None:
    h = Harness()
    h.pad.begin(7, 1)
    h.clock.now = START_TIMEOUT_S - 0.1
    h.pad.check_time()
    assert h.reports == []

    h.clock.now = START_TIMEOUT_S + 0.1
    h.pad.check_time()
    assert [t for t, _ in h.reports] == ["game.failed"]


def test_a_game_that_runs_too_long_fails_and_stops_the_board() -> None:
    h = Harness()
    h.pad.begin(7, 1)
    h.play(["GAME_START"])
    h.clock.now = GAME_TIMEOUT_S + 1
    h.pad.check_time()

    assert [t for t, _ in h.reports] == ["game.failed"]
    assert h.port.written[-1] == b"ABORT\n"


def test_abort_stops_the_board_and_reports_nothing() -> None:
    h = Harness()
    h.pad.begin(7, 1)
    h.pad.abort()
    h.play(["ABORTED"])

    assert h.port.written == [b"START,1\n", b"ABORT\n"]
    assert h.reports == []
