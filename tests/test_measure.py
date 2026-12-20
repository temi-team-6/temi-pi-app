from __future__ import annotations

import pytest

from temi_pi.measure import Observation, Person, TrialMeasurement

COURSE_M = 4.0


def person(progress: float, height: float = 300.0, source: str = "ankle", conf: float = 0.9,
           left: float = 300.0, feet: float | None = None) -> Person:
    """feet를 주지 않으면 두 발을 모은 사람이다(두 발목 가운데 = 앞발)."""
    return Person(progress=progress, source=source, conf=conf, height=height, left=left, right=left + 60,
                  feet=progress if feet is None else feet)


def frame(t: float, *persons: Person) -> Observation:
    return Observation(t=t, persons=persons)


def walk(trial: TrialMeasurement, *, speed_mps: float, start: float, t0: float, fps: float,
         until_t: float, extra: tuple[Person, ...] = ()) -> None:
    t = t0
    while t <= until_t and not trial.done:
        trial.feed(frame(t, person(start + speed_mps / COURSE_M * (t - t0)), *extra))
        t += 1.0 / fps


def new_trial(**kwargs: float) -> TrialMeasurement:
    return TrialMeasurement(7, course_m=COURSE_M, **kwargs)


@pytest.mark.parametrize("fps", [3.0, 10.0, 30.0])
def test_speed_is_accurate_at_low_frame_rates(fps: float) -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.15)))
    trial.go(0.5)
    walk(trial, speed_mps=1.2, start=-0.15, t0=0.5, fps=fps, until_t=10.0)

    result = trial.result()

    assert trial.done and not trial.timed_out
    assert result["speed_mps"] == pytest.approx(1.2, rel=0.01)
    assert result["duration_s"] == pytest.approx(COURSE_M / 1.2, rel=0.01)
    assert result["stopped"] is False and result["early_start"] is False
    assert result["max_persons"] == 1
    assert result["min_confidence"] == pytest.approx(0.9)


def test_ready_needs_someone_before_the_start_line_and_others_may_be_around() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(0.1)))
    assert not trial.ready
    trial.feed(frame(0.1, person(-0.1), person(-0.4, left=50), person(0.6, left=500)))
    assert trial.ready


def test_the_walker_is_followed_even_when_a_bystander_looks_bigger() -> None:
    trial = new_trial()
    bystander = person(-0.3, height=420, left=40)
    trial.feed(frame(0.0, person(-0.1, height=250), bystander))
    trial.go(0.0)
    walk(trial, speed_mps=1.2, start=-0.1, t0=0.0, fps=10, until_t=10.0, extra=(bystander,))

    result = trial.result()
    assert result["speed_mps"] == pytest.approx(1.2, rel=0.01)
    assert result["max_persons"] == 1


def test_crossing_the_start_line_before_go_is_an_early_start() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.feed(frame(0.3, person(0.1)))
    trial.go(0.5)

    assert trial.result()["early_start"] is True


def test_stepping_over_the_start_line_and_back_before_go_is_not_an_early_start() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.feed(frame(0.1, person(0.06)))  # 자리를 고치다 발끝이 선을 넘음
    trial.feed(frame(0.2, person(-0.04)))
    trial.go(10.0)

    assert trial.result()["early_start"] is False


def test_standing_still_inside_the_course_is_a_stop() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    walk(trial, speed_mps=1.0, start=-0.05, t0=0.0, fps=10, until_t=1.5)
    middle = -0.05 + 1.0 / COURSE_M * 1.5
    t = 1.6
    while t < 3.6:
        trial.feed(frame(t, person(middle)))
        t += 0.1
    walk(trial, speed_mps=1.0, start=middle, t0=3.6, fps=10, until_t=10.0)

    result = trial.result()
    assert result["stopped"] is True
    assert result["speed_mps"] is not None


def test_standing_still_for_a_moment_is_not_a_stop() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    walk(trial, speed_mps=1.0, start=-0.05, t0=0.0, fps=10, until_t=1.5)
    middle = -0.05 + 1.0 / COURSE_M * 1.5
    t = 1.6
    while t < 2.5:  # 1초 서 있다: 1초 창의 속도가 기준 아래인 것은 STOP_CONFIRM_S보다 짧다
        trial.feed(frame(t, person(middle)))
        t += 0.1
    walk(trial, speed_mps=1.0, start=middle, t0=2.5, fps=10, until_t=10.0)

    assert trial.result()["stopped"] is False


def test_bringing_the_back_foot_up_beside_the_planted_front_foot_is_not_a_stop() -> None:
    # 검사 205·213: 앞발이 1초 넘게 딛고 있는 동안 뒷발이 앞발 옆까지 온다. 앞발만 보면 멈춘 것 같다.
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    walk(trial, speed_mps=0.6, start=-0.05, t0=0.0, fps=10, until_t=2.0)
    front = -0.05 + 0.6 / COURSE_M * 2.0
    step = 0.45 / COURSE_M
    t = 2.1
    while t < 3.3:
        back = min(front, front - step + step * (t - 2.0) / 1.3)
        trial.feed(frame(t, person(front, feet=(front + back) / 2)))
        t += 0.1
    walk(trial, speed_mps=0.6, start=front, t0=3.3, fps=10, until_t=12.0)

    result = trial.result()
    assert result["stopped"] is False
    assert result["speed_mps"] is not None


def test_the_walker_is_not_lost_to_a_still_detection_at_the_same_progress_elsewhere_in_the_frame() -> None:
    trial = new_trial()
    edge = person(0.6, height=290, left=0)  # 화면 왼쪽 끝에 계속 잡히는, 움직이지 않는 검출
    trial.feed(frame(0.0, person(-0.1, left=300), edge))
    trial.go(0.0)
    t, progress = 0.0, -0.1
    while not trial.done and t < 10:
        t += 0.1
        progress += 1.2 / COURSE_M * 0.1
        trial.feed(frame(t, person(progress, height=250, left=300 - 40 * t), edge))

    assert trial.result()["speed_mps"] == pytest.approx(1.2, rel=0.02)


def test_someone_crossing_the_walkers_path_is_reported() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    walk(trial, speed_mps=1.2, start=-0.05, t0=0.0, fps=10, until_t=10.0, extra=(person(0.6, height=200),))

    assert trial.result()["max_persons"] == 2


def test_someone_standing_beside_the_course_is_not_in_the_way() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    walk(trial, speed_mps=1.2, start=-0.05, t0=0.0, fps=10, until_t=10.0, extra=(person(0.5, left=520),))

    assert trial.result()["max_persons"] == 1


def test_no_end_crossing_times_out_without_a_speed() -> None:
    trial = new_trial(timeout_s=15.0)
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    walk(trial, speed_mps=0.1, start=-0.05, t0=0.0, fps=10, until_t=16.0)

    result = trial.result()
    assert trial.done and trial.timed_out
    assert result["speed_mps"] is None and result["duration_s"] is None


def test_expire_without_frames_finishes_the_trial() -> None:
    trial = new_trial(timeout_s=15.0)
    trial.go(0.0)
    trial.expire(14.9)
    assert not trial.done
    trial.expire(15.0)
    assert trial.done and trial.result()["speed_mps"] is None


def test_crossing_is_not_interpolated_across_a_long_detection_gap() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    trial.feed(frame(0.1, person(-0.03)))
    trial.feed(frame(1.5, person(0.15)))
    assert trial.start_t is None


def test_lowest_gait_confidence_during_the_walk_is_reported() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.05)))
    trial.go(0.0)
    trial.feed(frame(0.1, person(-0.03, conf=0.8)))
    trial.feed(frame(0.2, person(0.03, conf=0.35)))
    trial.feed(frame(0.3, person(0.08, conf=0.7)))

    assert trial.result()["min_confidence"] == pytest.approx(0.35)


def fall_trial(heights: list[float], *, fps: float = 10.0, downs: list[bool | None] | None = None,
               moving: bool = False) -> TrialMeasurement:
    """Walks at 1 m/s for 1.5 s with the given box heights, one per frame after that, standing still unless moving."""
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.1)))
    trial.go(0.0)
    walk(trial, speed_mps=1.0, start=-0.1, t0=0.0, fps=fps, until_t=1.5)
    at = -0.1 + 1.0 / COURSE_M * 1.5
    for i, height in enumerate(heights):
        t = 1.5 + (i + 1) / fps
        if moving:
            at += 1.0 / COURSE_M / fps
        down = downs[i] if downs is not None else None
        trial.feed(frame(t, Person(progress=at, source="ankle", conf=0.9, height=height, left=300, right=360, down=down)))
    return trial


def test_a_sudden_drop_that_stays_still_is_a_fall() -> None:
    trial = fall_trial([190.0] * 20)  # 300px에서 190px로(검사 191: 304 -> 196), 2초 그대로

    assert trial.fallen and trial.done


def test_getting_up_within_the_confirm_time_is_not_a_fall() -> None:
    trial = fall_trial([190.0] * 8 + [300.0] * 12)

    assert not trial.fallen


def test_walking_away_shrinks_slowly_and_is_not_a_fall() -> None:
    trial = fall_trial([300.0 * (0.985 ** (i + 1)) for i in range(30)], moving=True)  # 0.6초에 9%씩

    assert not trial.fallen


def test_either_the_skeleton_or_the_box_can_tell_a_fall() -> None:
    lying = fall_trial([300.0] * 20, downs=[True] * 20)  # 상자는 그대로여도 관절은 누웠다
    # 검사 191: 상체를 세운 채 주저앉아 관절은 서 있다고 봤지만 상자는 36% 작아졌다
    sat_upright = fall_trial([190.0] * 20, downs=[False] * 20)

    assert lying.fallen
    assert sat_upright.fallen


def test_a_person_still_moving_on_the_floor_is_not_yet_confirmed() -> None:
    trial = fall_trial([190.0] * 14, moving=True)  # 1.4초 동안 0.35m 움직였다

    assert not trial.fallen


def test_someone_filling_the_frame_in_front_of_the_camera_is_not_a_fall() -> None:
    trial = new_trial()
    trial.feed(frame(0.0, person(-0.1)))
    trial.go(0.0)
    for i in range(30):  # 검사 183: 카메라 바로 앞에 선 사람의 상자가 화면을 다 채워 가로가 더 길다
        trial.feed(frame(i / 10, Person(progress=0.0, source="ankle", conf=0.9, height=474, left=0, right=640,
                                        clipped=True)))

    assert not trial.fallen
