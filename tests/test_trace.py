from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from temi_pi.course import Course
from temi_pi.pose import Detection
from temi_pi.trace import TrialTrace

COURSE = Course(start=((0.2, 0.9), (0.8, 0.9)), end=((0.3, 0.4), (0.7, 0.4)))
WALKER = Detection((300.0, 100.0, 360.0, 400.0), True, 0.4, "ankle", 0.81, ((320, 395), (340, 398)))
SMALL = Detection((50.0, 200.0, 60.0, 230.0), False, None, None, 0.3, ((55, 229), (57, 229)))


def record(trace: TrialTrace, label: str, frames: int) -> None:
    trace.open(label)
    for i in range(frames):
        trace.write(np.zeros((480, 640, 3), dtype=np.uint8), i / 10, COURSE, (WALKER, SMALL))
    assert trace.close().wait(10)


def test_a_trial_leaves_a_video_and_one_detection_line_per_frame(tmp_path: Path) -> None:
    trace = TrialTrace(tmp_path)
    record(trace, "trial7_single", 3)

    (lines,) = tmp_path.glob("*_trial7_single.jsonl")
    rows = [json.loads(line) for line in lines.read_text().splitlines()]
    assert [r["t"] for r in rows] == [0.0, 0.1, 0.2]
    assert [p["kept"] for p in rows[0]["persons"]] == [True, False]
    assert rows[0]["persons"][0]["progress"] == 0.4
    video = cv2.VideoCapture(str(lines.with_suffix(".avi")))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 3


def test_only_the_newest_trials_are_kept(tmp_path: Path) -> None:
    trace = TrialTrace(tmp_path, keep=2)
    for n in (1, 2, 3):
        record(trace, f"trial{n}_single", 1)

    assert sorted(p.name.split("_", 1)[1] for p in tmp_path.glob("*.jsonl")) == ["trial2_single.jsonl",
                                                                                 "trial3_single.jsonl"]
    assert len(list(tmp_path.glob("*.avi"))) == 2
