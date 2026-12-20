from __future__ import annotations

import cv2
import numpy as np

from temi_pi.course import Course
from temi_pi.lines import KEEP_S, CourseTracker, find_course, find_strips

W, H = 640, 480
LOW, HIGH = (80, 70, 60), (110, 255, 255)
FLOOR_TOP = 0.35
NEAR = ((240, 440), (442, 383))
FAR = ((70, 226), (182, 220))
TAPE = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[87, 127, 150]]]), cv2.COLOR_HSV2BGR)[0, 0])
FAINT = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[98, 20, 150]]]), cv2.COLOR_HSV2BGR)[0, 0])
SEAM = (185, 185, 185)  # 실제 타일 이음새처럼 바닥보다 조금만 어둡다
GREY_TAPE = (110, 110, 110)  # 멀어서 색이 날아간 끝선 테이프


def floor() -> np.ndarray:
    image = np.full((H, W, 3), 205, np.uint8)
    for y in range(180, H, 40):
        cv2.line(image, (0, y), (W, y + 15), SEAM, 1)
    for x in range(0, W, 80):
        cv2.line(image, (x, H), (x + 60, 180), SEAM, 1)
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


def test_a_small_teal_glint_below_the_start_tape_is_not_the_start() -> None:
    image = both_lines()
    cv2.line(image, (40, 462), (100, 470), TAPE, 3)  # 의자 모서리가 잠깐 청록색으로 보인다

    course = find_course(image, LOW, HIGH, FLOOR_TOP)

    assert course is not None
    assert close_to(course.start, NEAR)


def normalized(line: tuple[tuple[int, int], tuple[int, int]]) -> tuple[tuple[float, float], tuple[float, float]]:
    (x1, y1), (x2, y2) = line
    return (x1 / W, y1 / H), (x2 / W, y2 / H)


REFERENCE = Course(start=normalized(NEAR), end=normalized(FAR))


def grey_far_line(line: tuple[tuple[int, int], tuple[int, int]] = FAR) -> np.ndarray:
    image = tape(floor(), NEAR, 8)
    cv2.line(image, line[0], line[1], GREY_TAPE, 2)
    return image


def test_near_the_reference_a_grey_end_tape_is_found_and_dark_edges_elsewhere_are_not() -> None:
    image = grey_far_line()
    cv2.line(image, (420, 250), (600, 262), (60, 60, 60), 3)  # 선반 모서리

    course = find_course(image, LOW, HIGH, FLOOR_TOP, REFERENCE)

    assert course is not None
    assert close_to(course.start, NEAR)
    assert max(on_line(course.end, p) for p in FAR) <= 2.0


def test_the_end_is_searched_where_the_start_moved_to() -> None:
    image = tape(floor(), MOVED_NEAR, 8)
    moved_far = ((70, 201), (182, 195))  # Temi가 고개를 들어 화면 전체가 25px 올라갔다
    cv2.line(image, moved_far[0], moved_far[1], GREY_TAPE, 2)

    course = find_course(image, LOW, HIGH, FLOOR_TOP, REFERENCE)

    assert course is not None
    assert close_to(course.start, MOVED_NEAR)
    assert max(on_line(course.end, p) for p in moved_far) <= 2.0


def test_no_end_tape_in_the_band_is_no_course_not_a_guessed_line() -> None:
    image = grey_far_line(((70, 286), (182, 280)))  # 예상한 곳보다 60px 아래

    assert find_course(image, LOW, HIGH, FLOOR_TOP, REFERENCE) is None
    assert find_course(tape(floor(), NEAR, 8), LOW, HIGH, FLOOR_TOP, REFERENCE) is None


def test_a_start_tape_far_from_the_reference_is_no_course() -> None:
    image = tape(floor(), ((240, 330), (442, 273)), 8)  # Temi가 다른 자리에 섰다: 시작선이 110px 위
    cv2.line(image, FAR[0], FAR[1], GREY_TAPE, 2)

    assert find_course(image, LOW, HIGH, FLOOR_TOP, REFERENCE) is None


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


MOVED_NEAR = ((240, 415), (442, 358))


def shifted() -> np.ndarray:
    return tape(tape(floor(), MOVED_NEAR, 8), ((70, 246), (182, 240)), 5)


class Tracked:
    def __init__(self) -> None:
        self.frames = [both_lines()]
        self.applied: list[Course] = []
        self.clock = FakeClock()
        self.tracker = CourseTracker(lambda: self.frames[-1], LOW, HIGH, FLOOR_TOP, self.applied.append,
                                     clock=self.clock)

    def look(self, frame: np.ndarray | None = None, times: int = 1) -> Course | None:
        if frame is not None:
            self.frames.append(frame)
        found = None
        for _ in range(times):
            self.clock.now += 0.2
            found = self.tracker.locate()
        return found


def test_lines_count_only_after_three_agreeing_finds() -> None:
    t = Tracked()

    assert t.look(times=2) is None
    found = t.look()
    assert found is not None and close_to(found.start, NEAR) and close_to(found.end, FAR)
    assert t.applied == [found]


def test_one_odd_find_keeps_the_agreed_lines() -> None:
    t = Tracked()
    first = t.look(times=3)

    assert t.look(shifted()) == first
    assert t.look(both_lines()) == first


def test_a_far_line_whose_slope_wobbles_still_agrees() -> None:
    t = Tracked()
    first = t.look(times=3)
    wobble = tape(tape(floor(), NEAR, 8), ((90, 227), (162, 219)), 5)

    assert t.look(wobble, times=3) == first


def test_after_the_view_turns_the_old_lines_are_not_used() -> None:
    t = Tracked()
    t.look(times=3)

    t.look(shifted())
    assert t.look(shifted()) is None
    moved = t.look(shifted())
    assert moved is not None and close_to(moved.start, MOVED_NEAR)


def test_a_covered_tape_keeps_the_last_agreed_lines_for_a_while() -> None:
    t = Tracked()
    first = t.look(times=3)
    covered = both_lines()
    cv2.rectangle(covered, (200, 370), (480, 450), (40, 40, 40), -1)

    assert t.look(covered, times=20) == first
    t.clock.now += KEEP_S
    assert t.tracker.locate() is None


def test_tracker_without_a_frame_finds_nothing() -> None:
    tracker = CourseTracker(lambda: None, LOW, HIGH, FLOOR_TOP, lambda course: None)

    assert tracker.locate() is None
