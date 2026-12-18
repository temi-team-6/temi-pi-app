from __future__ import annotations

import pytest

from temi_pi.config import load_config
from temi_pi.course import Course, parse_line

W, H = 640, 480
NEAR = parse_line("0.2288,0.7662,0.7207,0.8980")
FAR = parse_line("0.5429,0.5522,0.7859,0.5825")


def on(line: tuple[tuple[float, float], tuple[float, float]], f: float) -> tuple[float, float]:
    (x1, y1), (x2, y2) = line
    return (x1 + (x2 - x1) * f) * W, (y1 + (y2 - y1) * f) * H


def test_progress_is_zero_on_the_start_line_and_one_on_the_end_line() -> None:
    course = Course(start=NEAR, end=FAR)

    for f in (0.0, 0.5, 1.0, 1.5):
        assert course.progress(*on(NEAR, f), W, H) == pytest.approx(0.0, abs=1e-9)
        assert course.progress(*on(FAR, f), W, H) == pytest.approx(1.0, abs=1e-9)


def test_progress_grows_from_start_to_end_and_is_negative_behind_the_start() -> None:
    course = Course(start=NEAR, end=FAR)
    x0, y0 = on(NEAR, 0.6)
    x1, y1 = on(FAR, 0.4)
    values = [course.progress(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, W, H) for s in (-0.2, 0.25, 0.5, 0.75, 1.2)]

    assert values[0] < 0 < values[1] < values[2] < values[3] < 1 < values[4]


def test_walking_the_other_way_swaps_the_lines_and_the_point_order_does_not_matter() -> None:
    forward = Course(start=NEAR, end=FAR)
    backward = Course(start=(FAR[1], FAR[0]), end=(NEAR[1], NEAR[0]))
    x, y = 320.0, 330.0

    assert backward.progress(x, y, W, H) == pytest.approx(1.0 - forward.progress(x, y, W, H))


def test_parallel_lines_give_a_linear_progress() -> None:
    course = Course(start=((0.0, 0.9), (1.0, 0.9)), end=((0.0, 0.5), (1.0, 0.5)))

    assert course.progress(100, 0.7 * H, W, H) == pytest.approx(0.5)
    assert course.progress(500, 0.8 * H, W, H) == pytest.approx(0.25)


@pytest.mark.parametrize("text", ["0.1,0.2,0.3", "0.1,0.2,0.3,1.5", "0.1,0.2,0.1,0.2"])
def test_bad_lines_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_line(text)


def test_config_reads_both_lines(tmp_path, monkeypatch) -> None:
    env = tmp_path / ".env"
    env.write_text("PI_TOKEN=t\nSTART_LINE=0.2288,0.7662,0.7207,0.8980\nEND_LINE=0.5429,0.5522,0.7859,0.5825\n")
    for key in ("START_LINE", "END_LINE", "PI_TOKEN"):
        monkeypatch.delenv(key, raising=False)

    config = load_config(env)

    assert config.course == Course(start=NEAR, end=FAR)
