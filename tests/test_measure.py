from __future__ import annotations

import pytest

from temi_pi.measure import Observation, Person, TrialMeasurement

COURSE_M = 4.0


def person(progress: float, height: float = 300.0, source: str = "ankle", conf: float = 0.9,
           left: float = 300.0) -> Person:
    return Person(progress=progress, source=source, conf=conf, height=height, left=left, right=left + 60)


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
