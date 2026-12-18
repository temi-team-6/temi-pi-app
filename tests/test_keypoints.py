from __future__ import annotations

from temi_pi.keypoints import gait_confidence, reference_progress

BOX = (100.0, 50.0, 300.0, 450.0)


def toward_top(x: float, y: float) -> float:
    return (460.0 - y) / 200.0


def keypoints(left_ankle_y: float = 440, right_ankle_y: float = 400) -> list[list[float]]:
    points = [[200.0, 250.0] for _ in range(17)]
    points[15], points[16] = [180.0, left_ankle_y], [220.0, right_ankle_y]
    return points


def conf(hips: float = 0.9, knees: float = 0.9, ankles: float = 0.9) -> list[float]:
    values = [0.5] * 17
    values[11] = values[12] = hips
    values[13] = values[14] = knees
    values[15] = values[16] = ankles
    return values


def test_the_leading_ankle_is_the_one_furthest_along_the_course() -> None:
    assert reference_progress(keypoints(), conf(), BOX, progress=toward_top, ankle_conf=0.3) == (0.3, "ankle")


def test_one_visible_ankle_is_enough() -> None:
    c = conf()
    c[16] = 0.1

    assert reference_progress(keypoints(), c, BOX, progress=toward_top, ankle_conf=0.3) == (0.1, "ankle")


def test_hidden_ankles_fall_back_to_the_bottom_of_the_box() -> None:
    assert reference_progress(keypoints(), conf(ankles=0.1), BOX, progress=toward_top,
                              ankle_conf=0.3) == (0.05, "box")


def test_gait_confidence_takes_the_better_side_of_each_joint_pair() -> None:
    c = conf(hips=0.9, knees=0.8, ankles=0.9)
    c[13] = 0.2
    c[16] = 0.4

    assert gait_confidence(c) == 0.8
