from __future__ import annotations

import numpy as np

from temi_pi.course import Course
from temi_pi.pose import across_frame, draw_course

W, H = 640, 480


def test_a_short_segment_reaches_both_sides_of_the_frame_on_the_same_line() -> None:
    ends = across_frame((156, 227), (207, 224), W, H)

    assert ends is not None
    (x1, y1), (x2, y2) = ends
    assert (x1, x2) == (0, W - 1)
    slope = (224 - 227) / (207 - 156)
    assert abs(y1 - (227 - 156 * slope)) <= 1
    assert abs(y2 - (227 + (W - 1 - 156) * slope)) <= 1


def test_drawn_end_line_runs_past_the_detected_part() -> None:
    course = Course(start=((0.25, 0.9), (0.75, 0.9)), end=((0.45, 0.5), (0.55, 0.5)))

    image = draw_course(np.zeros((H, W, 3), np.uint8), course, [])

    assert image[240, 5].tolist() == [0, 0, 255]
    assert image[240, W - 5].tolist() == [0, 0, 255]
