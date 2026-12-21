from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from temi_pi.config import Config
from temi_pi.course import Course, parse_line
from temi_pi.measure import Observation, Person
from temi_pi.trial import TrialController

BEFORE_START = -0.1
COURSE = Course(start=parse_line("0.2,0.95,0.8,0.95"), end=parse_line("0.3,0.6,0.7,0.6"))


def config() -> Config:
    return Config(server="http://127.0.0.1:8000", pi_token="t", camera_index=0, camera_rotate=0, video_source="",
                  model_path=Path("m"), image_size=[256, 320], detection_conf=0.25, max_process_fps=10,
                  start_line=parse_line("0.2,0.95,0.8,0.95"), end_line=parse_line("0.3,0.6,0.7,0.6"), course_m=4.0,
                  min_person_height=0.25, ankle_conf=0.3, mic_device="", listen=True,
                  preview_port=None, line_detect=False, debug_video=False, tape_hsv_low=(80, 70, 60), tape_hsv_high=(110, 255, 255),
                  floor_top=0.35, arduino_port="")


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakePose:
    def __init__(self) -> None:
        self.running = False
        self.starts = 0

    def start(self, label: str) -> None:
        self.running = True
        self.starts += 1

    def stop(self) -> None:
        self.running = False


class FakeRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def prepare(self, trial_id: int, condition: str) -> None:
        self.calls.append(("prepare", (trial_id, condition)))

    def go(self, trial_id: int) -> None:
        self.calls.append(("go", trial_id))

    def finish(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("finish", payload["trial_id"]))
        return {**payload, "speech_upload": True, "word_count": None}

    def cancel(self) -> None:
        self.calls.append(("cancel", None))


class FakeListener:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.kept_for: list[float] = []

    def keep_alive(self, seconds: float = 120.0) -> None:
        self.calls.append("keep_alive")
        self.kept_for.append(seconds)

    def pause(self) -> None:
        self.calls.append("pause")

    def resume(self) -> None:
        self.calls.append("resume")


class FakeCourses:
    def __init__(self, found: list[bool]) -> None:
        self.found = found
        self.calls = 0

    def locate(self) -> Course | None:
        self.calls += 1
        return COURSE if self.found.pop(0) else None


class Harness:
    def __init__(self, courses: FakeCourses | None = None, count_people: Callable[[], int | None] | None = None) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.clock = FakeClock()
        self.pose = FakePose()
        self.recorder = FakeRecorder()
        self.listener = FakeListener()
        self.controller = TrialController(config(), self.send, self.pose, self.recorder, self.listener, courses,
                                          count_people=count_people, clock=self.clock)

    async def send(self, type_: str, payload: dict[str, Any]) -> None:
        self.sent.append((type_, payload))

    def types(self) -> list[str]:
        return [t for t, _ in self.sent]

    def see(self, progress: float = BEFORE_START) -> None:
        self.controller.observe(Observation(t=self.clock.now,
                                            persons=(Person(progress=progress, source="ankle", conf=0.9, height=300),)))

    async def settle(self) -> None:
        for _ in range(3):
            await asyncio.sleep(0)


async def full_trial(h: Harness, condition: str) -> None:
    await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": condition}})
    assert h.pose.running
    h.see()
    await h.settle()
    assert h.types() == ["trial.ready"]

    await h.controller.handle({"type": "trial.go", "payload": {"trial_id": 5}})
    progress = BEFORE_START
    while h.pose.running:
        h.clock.now += 0.1
        progress += 1.2 / 4.0 * 0.1
        h.see(progress)
    await h.settle()


def test_start_ready_go_completed_with_speech_fields() -> None:
    async def scenario() -> None:
        h = Harness()
        await full_trial(h, "animals")

        assert h.types()[0] == "trial.ready" and h.types()[-1] == "trial.completed"
        assert "trial.progress" in h.types()
        completed = h.sent[-1][1]
        assert completed["trial_id"] == 5
        assert abs(completed["speed_mps"] - 1.2) < 0.02
        assert completed["speech_upload"] is True and completed["word_count"] is None
        assert [c[0] for c in h.recorder.calls] == ["prepare", "go", "finish"]
        assert not h.pose.running

    asyncio.run(scenario())


def test_listening_pauses_while_the_dual_task_walk_is_recorded() -> None:
    async def scenario() -> None:
        h = Harness()
        await full_trial(h, "countdown")

        assert h.listener.calls == ["keep_alive", "resume", "keep_alive", "pause", "resume"]

    asyncio.run(scenario())


def test_listening_continues_through_a_plain_walk() -> None:
    async def scenario() -> None:
        h = Harness()
        await full_trial(h, "single")

        assert "pause" not in h.listener.calls
        assert h.listener.calls.count("keep_alive") == 2

    asyncio.run(scenario())


def test_abort_during_a_dual_task_walk_resumes_listening() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "animals"}})
        h.see()
        await h.controller.handle({"type": "trial.go", "payload": {"trial_id": 5}})
        await h.controller.handle({"type": "trial.abort", "payload": {"trial_id": 5, "reason": "safety:fall"}})

        assert h.listener.calls[-2:] == ["keep_alive", "resume"]
        assert "pause" in h.listener.calls

    asyncio.run(scenario())


def test_ready_waits_until_the_tape_lines_are_found() -> None:
    async def scenario() -> None:
        courses = FakeCourses([False, False, True])
        h = Harness(courses)
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "single"}})
        h.see()
        h.clock.now += 0.6
        h.see()
        await h.settle()
        assert h.sent == [] and courses.calls == 2

        h.clock.now += 0.6
        h.see()
        h.see()
        await h.settle()
        assert h.types() == ["trial.ready"] and courses.calls == 3

    asyncio.run(scenario())


def test_tape_lines_are_not_looked_for_more_than_twice_a_second() -> None:
    async def scenario() -> None:
        courses = FakeCourses([False] * 10)
        h = Harness(courses)
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "single"}})
        for _ in range(5):
            h.see()

        assert courses.calls == 1

    asyncio.run(scenario())


class FakePad:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def begin(self, game_id: int, level: int) -> None:
        self.calls.append(("begin", (game_id, level)))

    def abort(self) -> None:
        self.calls.append(("abort", None))


def test_game_start_goes_to_the_button_pad_and_drops_an_unfinished_walk() -> None:
    async def scenario() -> None:
        h = Harness()
        pad = FakePad()
        h.controller._pad = pad
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "single"}})
        await h.controller.handle({"type": "game.start", "payload": {"game_id": 9, "game_type": "whack", "level": 2}})
        await h.controller.handle({"type": "game.abort", "payload": {}})

        assert pad.calls == [("begin", (9, 2)), ("abort", None)]
        assert h.controller.active_trial is None and not h.pose.running

    asyncio.run(scenario())


def test_game_start_without_a_button_pad_tells_the_server_it_failed() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "game.start", "payload": {"game_id": 9, "game_type": "whack", "level": 1}})
        await h.settle()

        assert h.types() == ["game.failed"] and h.sent[0][1]["game_id"] == 9

    asyncio.run(scenario())


def test_ready_is_sent_once() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "single"}})
        for _ in range(5):
            h.see()
        await h.settle()
        assert h.types() == ["trial.ready"]

    asyncio.run(scenario())


def test_abort_stops_inference_and_drops_the_recording() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "countdown"}})
        await h.controller.handle({"type": "trial.abort", "payload": {"trial_id": 5, "reason": "no_person"}})

        assert not h.pose.running
        assert h.controller.active_trial is None
        assert h.recorder.calls[-1][0] == "cancel"
        h.see()
        await h.settle()
        assert h.sent == []

    asyncio.run(scenario())


def test_go_for_another_trial_is_ignored() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "single"}})
        await h.controller.handle({"type": "trial.go", "payload": {"trial_id": 9}})

        assert ("go", 9) not in h.recorder.calls
        assert h.controller.active_trial == 5

    asyncio.run(scenario())


def test_new_start_replaces_an_unfinished_trial() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "single"}})
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 6, "condition": "single"}})

        assert h.controller.active_trial == 6
        assert h.pose.running and h.pose.starts == 2

    asyncio.run(scenario())


def test_a_fall_sends_a_safety_alert_instead_of_a_result() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "trial.start", "payload": {"trial_id": 5, "condition": "single"}})
        h.see()
        await h.controller.handle({"type": "trial.go", "payload": {"trial_id": 5}})
        while h.pose.running:
            h.clock.now += 0.1
            h.controller.observe(Observation(t=h.clock.now, persons=(
                Person(progress=0.1, source="ankle", conf=0.9, height=300, down=True),)))  # 출발하자마자 넘어졌다
        await h.settle()

        assert h.types()[-1] == "safety.alert" and "trial.completed" not in h.types()
        assert h.sent[-1][1]["kind"] == "fall"
        assert h.recorder.calls[-1] == ("cancel", None)
        assert h.clock.now - 100.0 < 2.5  # 넘어진 뒤 1.5초 남짓에 알린다

    asyncio.run(scenario())


def test_a_visit_mutes_the_mic_while_temi_asks_and_opens_it_after() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "listen.stop", "payload": {}})
        assert h.listener.calls[-1] == "pause"

        await h.controller.handle({"type": "listen.start", "payload": {"seconds": 15}})

        assert h.listener.calls[-2:] == ["resume", "keep_alive"]
        assert h.listener.kept_for[-1] == 15.0
        assert not h.pose.running

    asyncio.run(scenario())


def test_presence_check_answers_with_the_people_in_view() -> None:
    async def scenario() -> None:
        h = Harness(count_people=lambda: 1)
        await h.controller.handle({"type": "presence.check", "payload": {"request_id": "r1"}})
        await h.settle()

        assert h.sent[-1] == ("presence.result", {"request_id": "r1", "persons": 1})

    asyncio.run(scenario())


def test_presence_check_without_a_camera_answers_unknown() -> None:
    async def scenario() -> None:
        h = Harness()
        await h.controller.handle({"type": "presence.check", "payload": {"request_id": "r2"}})
        await h.settle()

        assert h.sent[-1] == ("presence.result", {"request_id": "r2", "persons": None})

    asyncio.run(scenario())
