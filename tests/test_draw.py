from __future__ import annotations

import numpy as np

from temi_pi.course import Course
from temi_pi.pose import ANKLE_COLOR, JOINT_COLOR, across_frame, draw_course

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


def test_skeleton_draws_confident_joints_and_bones_and_skips_unsure_ones() -> None:
    course = Course(start=((0.0, 0.99), (0.01, 0.99)), end=((0.0, 0.98), (0.01, 0.98)))
    joints = [(0.0, 0.0, 0.0)] * 17
    joints[11], joints[13], joints[15] = (300.0, 100.0, 0.9), (300.0, 200.0, 0.9), (300.0, 300.0, 0.9)  # 왼쪽 엉덩이·무릎·발목
    joints[12], joints[14] = (400.0, 100.0, 0.9), (400.0, 200.0, 0.1)  # 오른쪽 무릎은 자신 없음

    image = draw_course(np.zeros((H, W, 3), np.uint8), course, [tuple(joints)])

    assert image[150, 300].tolist() == list(JOINT_COLOR)  # 엉덩이-무릎 뼈
    assert image[300, 300].tolist() == list(ANKLE_COLOR)  # 발목은 노랑
    assert image[150, 400].tolist() == [0, 0, 0]  # 자신 없는 무릎으로 가는 뼈는 그리지 않음
    assert image[200, 400].tolist() == [0, 0, 0]
