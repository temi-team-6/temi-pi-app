"""Walk measurement for one trial, from per-frame person positions.

A position is the course progress of the person's leading foot: 0 on the start line, 1 on the end
line (temi_pi.course). Line crossings are interpolated between the two frames around the line, so the
timing is finer than the frame interval.

Stops are judged on the point between the two feet instead (Person.feet). A slow walker who brings the back
foot up beside the planted leading foot, not past it, keeps the leading foot still for about a second, and
the leading foot alone read that as a stop (trials 205 and 213).
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass
from typing import Any

TRIAL_TIMEOUT_S = 15.0
GAP_RESET_S = 0.75
EARLY_START_MARGIN = 0.05
STOP_WINDOW_S = 1.0
STOP_SPEED_MPS = 0.15
STOP_CONFIRM_S = 0.5
MAX_STEP = 0.35
MAX_SIDESTEP = 1.0  # 한 프레임에 옆으로 움직일 수 있는 거리(직전 상자 높이의 배수)
OVERLAP_PX = 20.0
NEAR_DEPTH = 0.3
# 넘어짐: 자세가 무너진 채 FALL_CONFIRM_S 동안 FALL_MAX_MOVE_M보다 덜 움직이면 넘어진 것이다.
# 관절점이나 사람 상자 중 하나라도 무너졌다고 하면 무너진 것이다. 관절점이 서 있다고 해도 상자를 덮지 않는다:
# 검사 191에서 상체를 세운 채 주저앉은 사람을 관절점은 서 있다고 봤다.
# 상자는 가로가 세로보다 길거나, 직전 FALL_REF_S초 키의 FALL_HEIGHT_DROP배보다 작아지면 무너진 것이다.
# 멀어지며 걷는 사람은 0.6초에 10% 안팎 작아지고, 검사 191에서 넘어진 사람은 0.6초에 36% 작아졌다.
FALL_CONFIRM_S = 1.5
FALL_MAX_MOVE_M = 0.3
FALL_REF_S = 1.0
FALL_HEIGHT_DROP = 0.7


@dataclass(frozen=True)
class Person:
    progress: float
    source: str
    conf: float
    height: float
    left: float = 0.0
    right: float = 0.0
    down: bool | None = None  # 관절점으로 본 자세: 무너짐, 서 있음, 모름(None)
    clipped: bool = False  # 상자가 화면 가장자리에 잘렸다: 상자 모양으로는 자세를 알 수 없다
    feet: float | None = None  # 두 발목 가운데의 진행도(멈춤 판단용). 한쪽 발목이라도 안 보이면 None


@dataclass(frozen=True)
class Observation:
    t: float
    persons: tuple[Person, ...]


class TrialMeasurement:
    def __init__(self, trial_id: int, *, course_m: float, timeout_s: float = TRIAL_TIMEOUT_S) -> None:
        self.trial_id = trial_id
        self.course_m = course_m
        self.timeout_s = timeout_s
        self.ready = False
        self.went_at: float | None = None
        self.early_start = False
        self.start_t: float | None = None
        self.end_t: float | None = None
        self.start_source: str | None = None
        self.end_source: str | None = None
        self.max_persons = 0
        self.min_conf: float | None = None
        self.stopped = False
        self.fallen = False
        self.position_m: float | None = None
        self.frames = 0
        self.done = False
        self.timed_out = False
        self._prev: tuple[float, float] | None = None
        self._window: deque[tuple[float, float]] = deque()
        self._low_since: float | None = None
        self._last_person: Person | None = None
        self._heights: deque[tuple[float, float]] = deque()
        self._down_since: tuple[float, float] | None = None

    def go(self, t: float) -> None:
        self.went_at = t

    def expire(self, t: float) -> None:
        if not self.done and self.went_at is not None and t - self.went_at >= self.timeout_s:
            self.done = True
            self.timed_out = True

    def walker(self, obs: Observation) -> Person | None:
        """The person being measured. Once followed, the one whose position continues from the last frame
        (never the biggest one: a bystander near the camera looks bigger than the walker far away). Before
        that, the person before the start line who is nearest to it. Other people may be in the frame.
        """
        if self._prev is not None:
            last = self._prev[1]
            near = [p for p in obs.persons if abs(p.progress - last) <= MAX_STEP and self._beside_last(p)]
            return min(near, key=lambda p: abs(p.progress - last) + self._sidestep(p), default=None)
        waiting = [p for p in obs.persons if p.progress < 0]
        return max(waiting, key=lambda p: p.progress, default=None)

    def _sidestep(self, person: Person) -> float:
        """직전에 따라간 사람의 상자 가운데에서 옆으로 벗어난 거리(직전 상자 높이 단위)."""
        last = self._last_person
        if last is None or last.height <= 0:
            return 0.0
        return abs((person.left + person.right) - (last.left + last.right)) / 2 / last.height

    def _beside_last(self, person: Person) -> bool:
        return self._sidestep(person) <= MAX_SIDESTEP

    def feed(self, obs: Observation) -> None:
        if self.done:
            return
        if self._prev is not None and obs.t - self._prev[0] > GAP_RESET_S and self.went_at is None:
            self._prev, self._last_person = None, None
        main = self.walker(obs)

        if self.went_at is None or obs.t < self.went_at:
            if main is not None and main.progress < 0:
                self.ready = True
            if self.ready and main is not None:
                if main.progress > EARLY_START_MARGIN:
                    self.early_start = True
                elif main.progress < 0:  # 안내를 듣는 동안 선을 밟았다가 물러선 것은 미리 출발이 아니다
                    self.early_start = False
            if main is not None:
                self._prev, self._last_person = (obs.t, main.progress), main
            return

        self.frames += 1
        if main is None:
            self.expire(obs.t)
            return
        self.max_persons = max(self.max_persons, 1 + sum(1 for p in obs.persons if p is not main and _in_the_way(p, main)))
        if self.min_conf is None or main.conf < self.min_conf:
            self.min_conf = main.conf
        self.position_m = min(max(main.progress, 0.0), 1.0) * self.course_m

        prev = self._prev if self._prev is not None and obs.t - self._prev[0] <= GAP_RESET_S else None
        if prev is not None:
            if self.start_t is None and prev[1] < 0.0 <= main.progress:
                self.start_t = _interpolate(prev, (obs.t, main.progress), 0.0)
                self.start_source = main.source
            if self.end_t is None and prev[1] < 1.0 <= main.progress:
                self.end_t = _interpolate(prev, (obs.t, main.progress), 1.0)
                self.end_source = main.source
                self.done = True
        if self.start_t is not None and not self.done and main.feet is not None:
            self._check_stop(obs.t, main.feet)
        if not self.done:
            self._check_fall(obs.t, main)
        self._prev, self._last_person = (obs.t, main.progress), main
        self.expire(obs.t)

    def _check_stop(self, t: float, progress: float) -> None:
        self._window.append((t, progress))
        while self._window and t - self._window[0][0] > STOP_WINDOW_S:
            self._window.popleft()
        old_t, old_progress = self._window[0]
        if t - old_t < 0.8 * STOP_WINDOW_S:
            return
        if abs(progress - old_progress) * self.course_m / (t - old_t) < STOP_SPEED_MPS:
            if self._low_since is None:
                self._low_since = t
            elif t - self._low_since >= STOP_CONFIRM_S:
                self.stopped = True
        else:
            self._low_since = None

    def _check_fall(self, t: float, person: Person) -> None:
        box_down: bool | None = None
        if not person.clipped:  # 카메라 바로 앞에 선 사람은 화면을 다 채워 가로가 더 길어 보인다(검사 183)
            usual = statistics.median(h for _, h in self._heights) if self._heights else None
            box_down = person.right - person.left > person.height or (
                usual is not None and person.height < FALL_HEIGHT_DROP * usual)
        if person.down is None and box_down is None:
            return
        down = bool(person.down) or bool(box_down)
        if not down:
            self._down_since = None
            if box_down is not None:
                self._heights.append((t, person.height))
                while t - self._heights[0][0] > FALL_REF_S:
                    self._heights.popleft()
            return
        if self._down_since is None or abs(person.progress - self._down_since[1]) * self.course_m > FALL_MAX_MOVE_M:
            self._down_since = (t, person.progress)  # 무너진 자세가 시작됐거나 아직 움직이고 있다
        elif t - self._down_since[0] >= FALL_CONFIRM_S:
            self.fallen = True
            self.done = True

    def result(self) -> dict[str, Any]:
        speed = duration = None
        if self.start_t is not None and self.end_t is not None and self.end_t > self.start_t:
            duration = self.end_t - self.start_t
            speed = self.course_m / duration
        return {
            "trial_id": self.trial_id,
            "speed_mps": round(speed, 3) if speed is not None else None,
            "duration_s": round(duration, 3) if duration is not None else None,
            "stopped": self.stopped,
            "max_persons": self.max_persons,
            "min_confidence": round(self.min_conf, 3) if self.min_conf is not None else None,
            "early_start": self.early_start,
            "raw": {
                "frames": self.frames,
                "timed_out": self.timed_out,
                "start_source": self.start_source,
                "end_source": self.end_source,
            },
        }


def _in_the_way(other: Person, walker: Person) -> bool:
    """Another person overlapping the walker's path: side by side in the frame and at about the same depth."""
    beside = other.left < walker.right + OVERLAP_PX and other.right > walker.left - OVERLAP_PX
    return beside and abs(other.progress - walker.progress) <= NEAR_DEPTH


def _interpolate(prev: tuple[float, float], cur: tuple[float, float], line: float) -> float:
    (t0, p0), (t1, p1) = prev, cur
    if p1 == p0:
        return t1
    return t0 + (line - p0) / (p1 - p0) * (t1 - t0)
