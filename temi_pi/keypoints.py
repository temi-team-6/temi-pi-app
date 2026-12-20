from __future__ import annotations

import math
from collections.abc import Callable, Sequence

SHOULDERS = (5, 6)
HIPS = (11, 12)
ANKLES = (15, 16)
# 몸통(어깨→엉덩이)이 세로에서 이보다 많이 기울면 누운 자세다. 다리와 몸통 길이 비율로 주저앉음을 보는 것은
# 쓰지 않는다: 정상 걷기에서도 카메라 각도에 따라 0.5~1.4로 흔들려, 검사 191에서 주저앉은 사람(0.74~0.96)과 겹쳤다.
# 주저앉음은 사람 상자가 자기 직전 키보다 갑자기 작아지는 것으로 본다(temi_pi.measure).
TORSO_TILT_DEG = 60.0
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


def feet_progress(points: Sequence[Sequence[float]], conf: Sequence[float], *,
                  progress: Callable[[float, float], float], ankle_conf: float) -> float | None:
    """Course progress of the point between the two ankles, or None unless both are seen. It keeps moving
    while the leading foot is planted and the other foot comes up beside it."""
    if any(conf[j] < ankle_conf for j in ANKLES):
        return None
    return sum(progress(points[j][0], points[j][1]) for j in ANKLES) / len(ANKLES)


def gait_confidence(conf: Sequence[float]) -> float:
    return min(max(conf[a], conf[b]) for a, b in GAIT_PAIRS)


def lying(points: Sequence[Sequence[float]], conf: Sequence[float], joint_conf: float) -> bool | None:
    """True when the torso lies (tilted more than TORSO_TILT_DEG from upright), False when it stands up,
    None when the shoulders or hips are not seen well enough to tell."""
    shoulder, hip = (_middle(points, conf, pair, joint_conf) for pair in (SHOULDERS, HIPS))
    if shoulder is None or hip is None:
        return None
    dx, dy = hip[0] - shoulder[0], hip[1] - shoulder[1]
    if math.hypot(dx, dy) < 1.0:
        return None
    return math.degrees(math.atan2(abs(dx), dy)) > TORSO_TILT_DEG


def _middle(points: Sequence[Sequence[float]], conf: Sequence[float], pair: tuple[int, int],
            joint_conf: float) -> tuple[float, float] | None:
    seen = [points[j] for j in pair if conf[j] >= joint_conf]
    if not seen:
        return None
    return sum(p[0] for p in seen) / len(seen), sum(p[1] for p in seen) / len(seen)
