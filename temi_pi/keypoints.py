from __future__ import annotations

from collections.abc import Callable, Sequence

ANKLES = (15, 16)
GAIT_PAIRS = ((11, 12), (13, 14), (15, 16))
# COCO 17점 뼈대: 얼굴, 팔, 몸통, 다리. 화면에 그리기만 하고 측정에는 발목만 쓴다.
BONES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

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
