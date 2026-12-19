"""Finds the start and end lines from coloured tape on the floor.

The camera rides on Temi, and Temi never stops at exactly the same heading, so lines fixed in pixels
drift off the floor marks. Tape pixels are picked by HSV colour, joined into long, roughly horizontal
strips (pieces of one tape split by a foot are merged back), and the two longest strips become the
course: the one lower in the frame, closer to the camera, is the start line.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np

from .config import HSV
from .course import Course, Line

log = logging.getLogger("lines")

MIN_PIECE_PIXELS = 12
MIN_LENGTH = 0.05
MIN_ELONGATION = 4.0
MIN_THICKNESS_PX = 1.5
MAX_TILT_DEG = 40.0
MERGE_ANGLE_DEG = 12.0
MERGE_DISTANCE_PX = 10.0
SHORT_PIECE_PX = 15.0
REFRESH_S = 1.0
KEEP_S = 60.0


class Strip:
    def __init__(self, points: np.ndarray) -> None:
        self.points = points
        self.center = points.mean(axis=0)
        _, _, vt = np.linalg.svd(points - self.center, full_matrices=False)
        direction = vt[0] if vt[0][0] >= 0 else -vt[0]
        self.direction = direction
        along = (points - self.center) @ direction
        self.ends = (self.center + along.min() * direction, self.center + along.max() * direction)
        self.length = float(along.max() - along.min())
        self.tilt = math.degrees(math.atan2(direction[1], direction[0]))

    @property
    def elongation(self) -> float:
        return self.length * self.length / len(self.points) if len(self.points) else 0.0

    def distance(self, point: np.ndarray) -> float:
        rel = point - self.center
        return float(abs(rel[0] * self.direction[1] - rel[1] * self.direction[0]))

    def line(self, width: int, height: int) -> Line:
        (x1, y1), (x2, y2) = self.ends

        def clamp(v: float) -> float:
            return min(1.0, max(0.0, v))

        return (clamp(x1 / width), clamp(y1 / height)), (clamp(x2 / width), clamp(y2 / height))


def tape_mask(frame: np.ndarray, low: HSV, high: HSV, floor_top: float) -> np.ndarray:
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(low), np.array(high))
    mask[: int(frame.shape[0] * floor_top)] = 0
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def find_strips(frame: np.ndarray, low: HSV, high: HSV, floor_top: float) -> list[Strip]:
    count, labels = cv2.connectedComponents(tape_mask(frame, low, high, floor_top), connectivity=8)
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    pieces = []
    for i in range(1, count):
        selected = ids == i
        if selected.sum() >= MIN_PIECE_PIXELS:
            pieces.append(Strip(np.column_stack((xs[selected], ys[selected])).astype(float)))
    width = frame.shape[1]
    return [s for s in _merge(pieces)
            if s.length >= MIN_LENGTH * width and s.elongation >= MIN_ELONGATION
            and len(s.points) >= MIN_THICKNESS_PX * s.length and abs(s.tilt) <= MAX_TILT_DEG]


def find_course(frame: np.ndarray, low: HSV, high: HSV, floor_top: float) -> Course | None:
    strips = sorted(find_strips(frame, low, high, floor_top), key=lambda s: s.length, reverse=True)[:2]
    if len(strips) < 2:
        return None
    near, far = sorted(strips, key=lambda s: s.center[1], reverse=True)
    height, width = frame.shape[:2]
    return Course(start=near.line(width, height), end=far.line(width, height))


def _merge(pieces: list[Strip]) -> list[Strip]:
    merged: list[Strip] = []
    for piece in sorted(pieces, key=lambda s: len(s.points), reverse=True):
        for i, strip in enumerate(merged):
            if _same_line(strip, piece):
                merged[i] = Strip(np.vstack((strip.points, piece.points)))
                break
        else:
            merged.append(piece)
    return merged


def _same_line(strip: Strip, piece: Strip) -> bool:
    if strip.distance(piece.center) > MERGE_DISTANCE_PX:
        return False
    if piece.length < SHORT_PIECE_PX:
        return True
    angle = abs(strip.tilt - piece.tilt) % 180.0
    return min(angle, 180.0 - angle) <= MERGE_ANGLE_DEG


class CourseTracker:
    """Keeps the course found on the tape. While no trial runs it looks again every second and hands each
    find to `apply`; a trial uses the newest find when a person covers part of the tape.
    """

    def __init__(self, latest_frame: Callable[[], np.ndarray | None], low: HSV, high: HSV, floor_top: float,
                 apply: Callable[[Course], None], *, clock: Callable[[], float] = time.monotonic) -> None:
        self._latest_frame = latest_frame
        self._low = low
        self._high = high
        self._floor_top = floor_top
        self._apply = apply
        self._clock = clock
        self._found: tuple[Course, float] | None = None
        self._stop = threading.Event()

    def detect(self) -> Course | None:
        frame = self._latest_frame()
        if frame is None:
            return None
        course = find_course(frame, self._low, self._high, self._floor_top)
        if course is not None:
            if self._found is None or self._found[0] != course:
                height, width = frame.shape[:2]
                log.info("tape lines: start %s, end %s px", *course.pixels(width, height))
            self._found = (course, self._clock())
            self._apply(course)
        return course

    def recent(self) -> Course | None:
        if self._found is not None and self._clock() - self._found[1] <= KEEP_S:
            return self._found[0]
        return None

    def locate(self) -> Course | None:
        return self.detect() or self.recent()

    def start(self, paused: Callable[[], bool]) -> None:
        threading.Thread(target=self._run, args=(paused,), name="lines", daemon=True).start()

    def close(self) -> None:
        self._stop.set()

    def _run(self, paused: Callable[[], bool]) -> None:
        while not self._stop.wait(REFRESH_S):
            if not paused():
                try:
                    self.detect()
                except Exception:
                    log.exception("tape line detection failed")
