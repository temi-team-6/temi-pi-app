"""Per-trial debug recording (DEBUG_VIDEO=1): the frames pose inference saw during one trial, with the tape lines
and every detected person drawn on them, and the same detections as one JSON line per frame.

Files stay on the Pi in recordings/ (<time>_<label>.avi and .jsonl); only the newest KEEP trials are kept.
Drawing and writing run in their own thread so inference is not slowed; when that thread falls behind, frames
are dropped and counted rather than queued without bound.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from .course import Course
from .pose import Detection, draw_course

log = logging.getLogger("trace")

KEEP = 30
FPS = 10.0
QUEUE_FRAMES = 30
KEPT = (0, 255, 0)
DROPPED = (160, 160, 160)


class TrialTrace:
    def __init__(self, directory: Path, *, keep: int = KEEP) -> None:
        self._dir = directory
        self._keep = keep
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=QUEUE_FRAMES)
        self._dropped = 0
        threading.Thread(target=self._run, name="trace", daemon=True).start()

    def open(self, label: str) -> None:
        self._queue.put(("open", label))

    def write(self, frame: np.ndarray, t: float, course: Course, detections: tuple[Detection, ...]) -> None:
        try:
            self._queue.put_nowait(("frame", (frame, t, course, detections)))
        except queue.Full:
            self._dropped += 1

    def close(self) -> threading.Event:
        """Finishes the current files. The returned event is set once they are written."""
        done = threading.Event()
        self._queue.put(("close", done))
        return done

    def _run(self) -> None:
        video: cv2.VideoWriter | None = None
        lines: TextIO | None = None
        path: Path | None = None
        frames = 0
        while True:
            kind, item = self._queue.get()
            try:
                if kind == "open":
                    path = self._dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{item}"
                    self._dir.mkdir(parents=True, exist_ok=True)
                    lines = path.with_suffix(".jsonl").open("w", encoding="utf-8")
                    video, frames, self._dropped = None, 0, 0
                elif kind == "frame" and lines is not None and path is not None:
                    frame, t, course, detections = item
                    if video is None:
                        height, width = frame.shape[:2]
                        video = cv2.VideoWriter(str(path.with_suffix(".avi")), cv2.VideoWriter_fourcc(*"MJPG"),
                                                FPS, (width, height))
                    video.write(draw_detections(draw_course(frame, course, []), t, detections))
                    lines.write(json.dumps({"t": round(t, 3), "persons": [_record(d) for d in detections]}) + "\n")
                    frames += 1
                elif kind == "close":
                    if lines is not None and path is not None:
                        lines.close()
                        if video is not None:
                            video.release()
                        log.info("trace saved: %s.avi (%s frames, %s dropped)", path, frames, self._dropped)
                        self._prune()
                    video, lines, path = None, None, None
                    item.set()
            except Exception:
                log.exception("trace %s failed", kind)
                if kind == "close":
                    item.set()

    def _prune(self) -> None:
        for old in sorted(self._dir.glob("*.jsonl"))[:-self._keep]:
            old.unlink(missing_ok=True)
            old.with_suffix(".avi").unlink(missing_ok=True)


def draw_detections(image: np.ndarray, t: float, detections: tuple[Detection, ...]) -> np.ndarray:
    for d in detections:
        x1, y1, x2, y2 = (round(v) for v in d.box)
        color = KEPT if d.kept else DROPPED
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        for point in d.ankles:
            cv2.circle(image, point, 4, (0, 255, 255), -1)
        text = f"{d.progress:.2f} {d.source} s{d.score:.2f}" if d.progress is not None else f"small s{d.score:.2f}"
        if d.down:
            text += " DOWN"
        cv2.putText(image, text, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.putText(image, f"t={t:.2f} persons={len(detections)}", (8, image.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return image


def _record(d: Detection) -> dict[str, Any]:
    return {
        "box": [round(v, 1) for v in d.box],
        "kept": d.kept,
        "progress": round(d.progress, 3) if d.progress is not None else None,
        "source": d.source,
        "feet": round(d.feet, 3) if d.feet is not None else None,
        "score": round(d.score, 3),
        "ankles": d.ankles,
        "joints": [[round(x, 1), round(y, 1), round(c, 2)] for x, y, c in d.joints],
        "down": d.down,
    }
