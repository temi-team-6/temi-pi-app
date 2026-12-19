"""Finds the start and end lines from coloured tape on the floor.

The camera rides on Temi, and Temi never stops at exactly the same heading, so lines fixed in pixels
drift off the floor marks. Tape pixels are picked by HSV colour, joined into long, roughly horizontal
strips (pieces of one tape split by a foot are merged back). The lowest strip, closest to the camera,
is the start line. The end line is a strip above it; far away the tape shrinks to a 1-2 px line whose
colour is mostly washed out, so when no strip is there it is searched as a thin line that is darker
than the floor and teal-tinted (grey tile seams have no hue), joined across gaps by a Hough transform.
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
REFRESH_S = 0.2
KEEP_S = 60.0
STABLE_WINDOW_S = 2.0
STABLE_FINDS = 3
AGREE_DEG = 3.0
AGREE_PX = 6.0
THIN_DARKER = 15
THIN_MIN_SATURATION = 6
THIN_KERNEL = 7
THIN_GAP_PX = 8
THIN_VOTES = 15
THIN_ABOVE_START_PX = 10
COLLINEAR_PX = 4.0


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
    strips = find_strips(frame, low, high, floor_top)
    if not strips:
        return None
    start = max(strips, key=lambda s: s.center[1])
    above = [s for s in strips if s is not start and s.center[1] < start.center[1]]
    top = min(start.ends[0][1], start.ends[1][1])
    end = max(above, key=lambda s: s.length) if above else find_thin_line(frame, low, high, floor_top, top)
    if end is None:
        return None
    height, width = frame.shape[:2]
    return Course(start=start.line(width, height), end=end.line(width, height))


def find_thin_line(frame: np.ndarray, low: HSV, high: HSV, floor_top: float, below_y: float) -> Strip | None:
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    darker = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (THIN_KERNEL, THIN_KERNEL)))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, saturation = hsv[..., 0], hsv[..., 1]
    mask = ((darker >= THIN_DARKER) & (hue >= low[0]) & (hue <= high[0])
            & (saturation >= THIN_MIN_SATURATION)).astype(np.uint8) * 255
    mask[: int(height * floor_top)] = 0
    mask[max(0, int(below_y) - THIN_ABOVE_START_PX):] = 0
    found = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=THIN_VOTES, minLineLength=int(MIN_LENGTH * width),
                            maxLineGap=THIN_GAP_PX)
    if found is None:
        return None
    segments = [Strip(np.array([[x1, y1], [x2, y2]], dtype=float)) for x1, y1, x2, y2 in found.reshape(-1, 4)]
    segments = [s for s in segments if abs(s.tilt) <= MAX_TILT_DEG]
    if not segments:
        return None
    best = max(segments, key=lambda s: s.length)
    ends = [p for s in segments if all(best.distance(p) <= COLLINEAR_PX for p in s.ends) for p in s.ends]
    return Strip(np.array(ends))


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
    """Keeps the course found on the tape. While no trial runs it looks five times a second; a find counts only
    when at least STABLE_FINDS finds of the last STABLE_WINDOW_S seconds agree with the newest find on both
    lines (angle and distance from the frame centre), and the one closest to the others (the medoid) is used,
    so a single odd find or the frames of a robot still turning do not move the lines. A trial uses the last agreed course when
    a person covers the tape, unless the recent finds point somewhere else (the view has changed).
    """

    def __init__(self, latest_frame: Callable[[], np.ndarray | None], low: HSV, high: HSV, floor_top: float,
                 apply: Callable[[Course], None], *, clock: Callable[[], float] = time.monotonic) -> None:
        self._latest_frame = latest_frame
        self._low = low
        self._high = high
        self._floor_top = floor_top
        self._apply = apply
        self._clock = clock
        self._finds: list[tuple[float, Course, tuple[float, ...]]] = []
        self._found: tuple[Course, tuple[float, ...], float] | None = None
        self._stop = threading.Event()

    def detect(self) -> Course | None:
        frame = self._latest_frame()
        if frame is None:
            return None
        now = self._clock()
        self._finds = [f for f in self._finds if now - f[0] <= STABLE_WINDOW_S]
        height, width = frame.shape[:2]
        course = find_course(frame, self._low, self._high, self._floor_top)
        if course is not None:
            self._finds.append((now, course, _shape(course, width, height)))
        if not self._finds:
            return None
        anchor = self._finds[-1][2]
        best = [f for f in self._finds if _agree(anchor, f[2])]
        if len(best) < STABLE_FINDS:
            return None
        _, chosen, shape = min(best, key=lambda f: sum(_distance(f[2], g[2]) for g in best))
        if self._found is None or not _agree(self._found[1], shape):
            log.info("tape lines: start %s, end %s px", *chosen.pixels(width, height))
        self._found = (chosen, shape, now)
        self._apply(chosen)
        return chosen

    def recent(self) -> Course | None:
        if self._found is None or self._clock() - self._found[2] > KEEP_S:
            return None
        if any(not _agree(self._found[1], f[2]) for f in self._finds):
            return None
        return self._found[0]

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


def _shape(course: Course, width: int, height: int) -> tuple[float, ...]:
    """Angle (degrees) and signed distance from the frame centre (px) of the start and the end line."""
    values: list[float] = []
    for (x1, y1), (x2, y2) in course.pixels(width, height):
        angle = math.atan2(y2 - y1, x2 - x1)
        cx, cy = width / 2, height / 2
        offset = ((x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)) / max(math.hypot(x2 - x1, y2 - y1), 1e-9)
        values += [math.degrees(angle), offset]
    return tuple(values)


def _agree(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(abs(a[i] - b[i]) <= AGREE_DEG and abs(a[i + 1] - b[i + 1]) <= AGREE_PX for i in (0, 2))


def _distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(abs(a[i] - b[i]) / AGREE_DEG + abs(a[i + 1] - b[i + 1]) / AGREE_PX for i in (0, 2))
