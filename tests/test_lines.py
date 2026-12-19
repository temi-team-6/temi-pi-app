from __future__ import annotations

import cv2
import numpy as np

from temi_pi.lines import KEEP_S, CourseTracker, find_course, find_strips

W, H = 640, 480
LOW, HIGH = (80, 70, 60), (110, 255, 255)
FLOOR_TOP = 0.35
NEAR = ((240, 440), (442, 383))
FAR = ((70, 226), (182, 220))
TAPE = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[87, 127, 150]]]), cv2.COLOR_HSV2BGR)[0, 0])
FAINT = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[98, 20, 150]]]), cv2.COLOR_HSV2BGR)[0, 0])


def floor() -> np.ndarray:
    image = np.full((H, W, 3), 205, np.uint8)
    for y in range(180, H, 40):
        cv2.line(image, (0, y), (W, y + 15), (150, 150, 150), 1)
    for x in range(0, W, 80):
        cv2.line(image, (x, H), (x + 60, 180), (150, 150, 150), 1)
    return image


def tape(image: np.ndarray, line: tuple[tuple[int, int], tuple[int, int]], thickness: int) -> np.ndarray:
    cv2.line(image, line[0], line[1], TAPE, thickness)
    return image


def pixels(line: tuple[tuple[float, float], tuple[float, float]]) -> list[tuple[float, float]]:
    return [(x * W, y * H) for x, y in line]


def close_to(found: tuple[tuple[float, float], tuple[float, float]], expected: tuple[tuple[int, int], ...],
             tolerance: float = 5.0) -> bool:
    return all(abs(fx - ex) <= tolerance and abs(fy - ey) <= tolerance
               for (fx, fy), (ex, ey) in zip(pixels(found), expected, strict=True))


def both_lines() -> np.ndarray:
    return tape(tape(floor(), NEAR, 8), FAR, 5)


def test_the_lower_tape_is_the_start_and_the_farther_one_the_end() -> None:
    course = find_course(both_lines(), LOW, HIGH, FLOOR_TOP)

    assert course is not None
    assert close_to(course.start, NEAR)
    assert close_to(course.end, FAR)


def test_a_foot_on_the_start_tape_keeps_one_start_line() -> None:
    image = both_lines()
    cv2.rectangle(image, (320, 380), (350, 440), (40, 40, 40), -1)

    course = find_course(image, LOW, HIGH, FLOOR_TOP)

    assert course is not None
    assert close_to(course.start, NEAR)


def test_door_frames_specks_and_tape_on_the_wall_are_not_lines() -> None:
    image = both_lines()
    cv2.line(image, (200, 60), (203, 230), TAPE, 3)
    for x in range(20, 600, 30):
        cv2.circle(image, (x, 300), 1, TAPE, -1)
    cv2.line(image, (300, 100), (500, 110), TAPE, 6)

    strips = find_strips(image, LOW, HIGH, FLOOR_TOP)

    assert len(strips) == 2


def faint_far_line() -> np.ndarray:
    image = tape(floor(), NEAR, 8)
    cv2.line(image, FAR[0], FAR[1], FAINT, 1)
    return image


def on_line(found: tuple[tuple[float, float], tuple[float, float]], point: tuple[int, int]) -> float:
    (x1, y1), (x2, y2) = pixels(found)
    dx, dy = x2 - x1, y2 - y1
    return abs(dx * (point[1] - y1) - dy * (point[0] - x1)) / (dx * dx + dy * dy) ** 0.5


def test_a_faint_one_pixel_end_line_far_away_is_found() -> None:
    course = find_course(faint_far_line(), LOW, HIGH, FLOOR_TOP)

    assert course is not None
    assert close_to(course.start, NEAR)
    assert close_to(course.end, FAR, tolerance=6.0)


def test_a_partly_covered_faint_end_line_is_still_the_same_line() -> None:
    image = faint_far_line()
    cv2.rectangle(image, (60, 200), (115, 240), (40, 40, 40), -1)

    course = find_course(image, LOW, HIGH, FLOOR_TOP)

    assert course is not None
    assert max(on_line(course.end, p) for p in FAR) <= 2.0


def test_grey_tile_seams_are_not_an_end_line() -> None:
    image = tape(floor(), NEAR, 8)
    cv2.line(image, FAR[0], FAR[1], (120, 120, 120), 1)

    assert find_course(image, LOW, HIGH, FLOOR_TOP) is None


def test_one_tape_is_not_a_course() -> None:
    assert find_course(tape(floor(), NEAR, 8), LOW, HIGH, FLOOR_TOP) is None


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_tracker_keeps_the_last_find_while_a_person_covers_the_tape() -> None:
    frames = [both_lines()]
    applied = []
    clock = FakeClock()
    tracker = CourseTracker(lambda: frames[-1], LOW, HIGH, FLOOR_TOP, applied.append, clock=clock)

    first = tracker.locate()
    covered = both_lines()
    cv2.rectangle(covered, (200, 370), (460, 450), (40, 40, 40), -1)
    frames.append(covered)
    clock.now = KEEP_S - 1

    assert first is not None and applied == [first]
    assert tracker.locate() == first
    clock.now = KEEP_S + 1
    assert tracker.locate() is None


def test_tracker_without_a_frame_finds_nothing() -> None:
    tracker = CourseTracker(lambda: None, LOW, HIGH, FLOOR_TOP, lambda course: None)

    assert tracker.locate() is None
