"""The walking course: the start and end lines drawn on the camera image.

Each line is two points given as fractions of the frame width and height. Progress is 0 on the start
line and 1 on the end line, measured by the signed distances to both lines, so the lines may be
slanted and need not be parallel (a floor line seen in perspective). Points are expected on the floor
(the feet), where the drawn lines are.
"""

from __future__ import annotations

from dataclasses import dataclass

Point = tuple[float, float]
Line = tuple[Point, Point]


def parse_line(text: str) -> Line:
    values = [float(v) for v in text.split(",")]
    if len(values) != 4 or not all(0.0 <= v <= 1.0 for v in values):
        raise ValueError(f"a line is x1,y1,x2,y2 as fractions between 0 and 1, got {text!r}")
    x1, y1, x2, y2 = values
    if (x1, y1) == (x2, y2):
        raise ValueError(f"the two points of a line must differ, got {text!r}")
    return (x1, y1), (x2, y2)


@dataclass(frozen=True)
class Course:
    start: Line
    end: Line

    def progress(self, x: float, y: float, width: int, height: int) -> float:
        d_start = _signed_distance(self.start, (x, y), width, height, toward=_midpoint(self.end))
        d_end = _signed_distance(self.end, (x, y), width, height, toward=_far_side(self.end, self.start))
        span = d_start - d_end
        return d_start / span if span > 0 else 0.0

    def pixels(self, width: int, height: int) -> tuple[tuple[tuple[int, int], ...], ...]:
        return tuple(tuple((round(px * width), round(py * height)) for px, py in line) for line in (self.start, self.end))


def _midpoint(line: Line) -> Point:
    (x1, y1), (x2, y2) = line
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _far_side(end: Line, start: Line) -> Point:
    (ex, ey), (sx, sy) = _midpoint(end), _midpoint(start)
    return 2 * ex - sx, 2 * ey - sy


def _signed_distance(line: Line, point: Point, width: int, height: int, *, toward: Point) -> float:
    """Pixel distance from the line, positive on the side of `toward`."""
    (x1, y1), (x2, y2) = line
    ax, ay, bx, by = x1 * width, y1 * height, x2 * width, y2 * height
    dx, dy = bx - ax, by - ay
    length = (dx * dx + dy * dy) ** 0.5

    def cross(px: float, py: float) -> float:
        return (dx * (py - ay) - dy * (px - ax)) / length

    sign = 1.0 if cross(toward[0] * width, toward[1] * height) > 0 else -1.0
    return sign * cross(*point)
