from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from .config import Config
from .course import Course
from .measure import Observation, TrialMeasurement
from .speech import DUAL_TASK

log = logging.getLogger("trial")

PROGRESS_INTERVAL_S = 0.5
NO_GO_LIMIT_S = 60.0
COURSE_RETRY_S = 0.5

Send = Callable[[str, dict[str, Any]], Awaitable[None]]


class Pose(Protocol):
    def start(self, label: str) -> None: ...
    def stop(self) -> None: ...


class Recorder(Protocol):
    def prepare(self, trial_id: int, condition: str) -> None: ...
    def go(self, trial_id: int) -> None: ...
    def finish(self, payload: dict[str, Any]) -> dict[str, Any]: ...
    def cancel(self) -> None: ...


class Listener(Protocol):
    def keep_alive(self, seconds: float = ...) -> None: ...
    def pause(self) -> None: ...
    def resume(self) -> None: ...


class CourseSource(Protocol):
    def locate(self) -> Course | None: ...


class GamePad(Protocol):
    def begin(self, game_id: int, level: int) -> None: ...
    def abort(self) -> None: ...


class TrialController:
    def __init__(self, config: Config, send: Send, pose: Pose, recorder: Recorder, listener: Listener,
                 courses: CourseSource | None = None, pad: GamePad | None = None,
                 count_people: Callable[[], int | None] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._courses = courses
        self._pad = pad
        self._count_people = count_people
        self._course_ready = True
        self._course_tried = 0.0
        self._config = config
        self._send = send
        self._pose = pose
        self._recorder = recorder
        self._listener = listener
        self._condition = ""
        self._clock = clock
        self._trial: TrialMeasurement | None = None
        self._ready_sent = False
        self._last_progress = 0.0
        self._timer: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def active_trial(self) -> int | None:
        return self._trial.trial_id if self._trial is not None else None

    async def handle(self, message: dict[str, Any]) -> None:
        payload = message.get("payload") or {}
        kind = message.get("type")
        if isinstance(kind, str) and kind.startswith("trial."):
            self._listener.keep_alive()
        match kind:
            case "hello":
                log.info("connected to server as %s", payload.get("device"))
            case "trial.start":
                self._start(int(payload["trial_id"]), str(payload.get("condition", "")))
            case "trial.go":
                self._go(int(payload["trial_id"]))
            case "trial.abort":
                self._abort(int(payload["trial_id"]), str(payload.get("reason", "")))
            case "game.start":
                self._start_game(int(payload["game_id"]), int(payload.get("level", 1)))
            case "game.abort":
                if self._pad is not None:
                    self._pad.abort()
            case "listen.stop":  # 방문에서 Temi가 묻기 시작했다. Temi 자기 목소리를 녹음하지 않는다
                self._listener.pause()
            case "listen.start":  # Temi가 묻기를 끝냈다. 검사 밖이라도 그동안 대답을 듣는다
                self._listener.resume()
                self._listener.keep_alive(float(payload["seconds"]))
            case "presence.check":
                self._spawn(self._report_presence(str(payload["request_id"])))
            case other:
                log.info("ignored %s", other)

    def observe(self, observation: Observation) -> None:
        trial = self._trial
        if trial is None:
            return
        if not self._course_ready:
            self._retry_course()
            return
        trial.feed(observation)
        if trial.ready and not self._ready_sent and trial.went_at is None:
            self._ready_sent = True
            self._spawn(self._send("trial.ready", {"trial_id": trial.trial_id}))
        if trial.went_at is not None and trial.position_m is not None and not trial.done:
            now = self._clock()
            if now - self._last_progress >= PROGRESS_INTERVAL_S:
                self._last_progress = now
                self._spawn(self._send("trial.progress",
                                       {"trial_id": trial.trial_id, "position_m": round(trial.position_m, 2)}))
        if trial.fallen:
            self._fall(trial)
        elif trial.done:
            self._finish(trial)

    async def _report_presence(self, request_id: str) -> None:
        """카메라에 보이는 사람 수. 추론은 수십 ms 걸려 기기 연결을 붙잡지 않게 다른 스레드에서 돌린다."""
        persons = await asyncio.to_thread(self._count_people) if self._count_people is not None else None
        await self._send("presence.result", {"request_id": request_id, "persons": persons})

    def _start(self, trial_id: int, condition: str) -> None:
        if self._trial is not None:
            log.warning("trial %s replaced by trial %s", self._trial.trial_id, trial_id)
            self._discard()
        self._trial = TrialMeasurement(trial_id, course_m=self._config.course_m)
        self._condition = condition
        self._ready_sent = False
        self._course_tried = self._clock()
        self._course_ready = self._courses is None or self._courses.locate() is not None
        if not self._course_ready:
            log.warning("trial %s: tape lines not found, waiting for them before measuring", trial_id)
        self._recorder.prepare(trial_id, condition)
        self._listener.resume()  # 방문에서 Temi가 묻는 도중(listen.stop) 끝나 멈춘 채 남았을 수 있다
        self._pose.start(f"trial{trial_id}_{condition}")
        self._timer = self._spawn(self._expire_after(trial_id, NO_GO_LIMIT_S, before_go=True))
        log.info("trial %s (%s): waiting for one person before the start line", trial_id, condition)

    def _go(self, trial_id: int) -> None:
        trial = self._trial
        if trial is None or trial.trial_id != trial_id:
            log.warning("trial.go for %s but the active trial is %s", trial_id, self.active_trial)
            return
        trial.go(self._clock())
        if self._condition in DUAL_TASK:
            self._listener.pause()  # 녹음이 마이크를 쓴다
        self._recorder.go(trial_id)
        self._cancel_timer()
        self._timer = self._spawn(self._expire_after(trial_id, trial.timeout_s + 0.5, before_go=False))
        log.info("trial %s: go", trial_id)

    def _start_game(self, game_id: int, level: int) -> None:
        if self._pad is None:
            log.warning("game %s: no button pad on this Pi", game_id)
            self._spawn(self._send("game.failed", {"game_id": game_id, "reason": "no button pad on this Pi"}))
            return
        if self._trial is not None:
            self._discard()
        self._pad.begin(game_id, level)

    def _retry_course(self) -> None:
        now = self._clock()
        if self._courses is None or now - self._course_tried < COURSE_RETRY_S:
            return
        self._course_tried = now
        if self._courses.locate() is not None:
            self._course_ready = True
            log.info("trial %s: tape lines found", self.active_trial)

    def _abort(self, trial_id: int, reason: str) -> None:
        if self._trial is None or self._trial.trial_id != trial_id:
            return
        log.info("trial %s aborted: %s", trial_id, reason)
        self._discard()

    def _finish(self, trial: TrialMeasurement) -> None:
        if self._trial is not trial:
            return
        self._pose.stop()
        self._cancel_timer()
        self._trial = None
        payload = self._recorder.finish(trial.result())
        self._listener.resume()
        log.info("trial %s done: speed=%s stopped=%s persons=%s conf=%s early=%s", trial.trial_id,
                 payload["speed_mps"], payload["stopped"], payload["max_persons"], payload["min_confidence"],
                 payload["early_start"])
        self._spawn(self._send("trial.completed", payload))

    def _fall(self, trial: TrialMeasurement) -> None:
        """넘어진 걸음은 재지 않는다. 서버가 검사를 멈추고 요양사에게 영상통화를 건다."""
        log.warning("trial %s: the walker is down and not moving, sending safety.alert", trial.trial_id)
        self._discard()
        self._spawn(self._send("safety.alert", {"kind": "fall", "detail": f"trial {trial.trial_id}"}))

    def _discard(self) -> None:
        self._pose.stop()
        self._cancel_timer()
        self._recorder.cancel()
        self._listener.resume()
        self._trial = None

    async def _expire_after(self, trial_id: int, seconds: float, *, before_go: bool) -> None:
        await asyncio.sleep(seconds)
        trial = self._trial
        if trial is None or trial.trial_id != trial_id:
            return
        if before_go:
            log.warning("trial %s: no trial.go within %ss, stopping inference", trial_id, seconds)
            self._discard()
            return
        trial.expire(self._clock())
        if trial.done:
            self._finish(trial)

    def _cancel_timer(self) -> None:
        if self._timer is not None and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None

    def _spawn(self, coro: Awaitable[None]) -> asyncio.Task[None]:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task
