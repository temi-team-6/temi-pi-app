from __future__ import annotations

from collections.abc import Callable, Sequence

ANKLES = (15, 16)
GAIT_PAIRS = ((11, 12), (13, 14), (15, 16))

Box = tuple[float, float, float, float]


def reference_progress(points: Sequence[Sequence[float]], conf: Sequence[float], box: Box, *,
                       progress: Callable[[float, float], float], ankle_conf: float) -> tuple[float, str]:
    ankles = [progress(points[j][0], points[j][1]) for j in ANKLES if conf[j] >= ankle_conf]
    if ankles:
        return max(ankles), "ankle"
    x1, _, x2, y2 = box
    return progress((x1 + x2) / 2.0, y2), "box"


def gait_confidence(conf: Sequence[float]) -> float:
    return min(max(conf[a], conf[b]) for a, b in GAIT_PAIRS)
