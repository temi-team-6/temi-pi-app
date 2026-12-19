from __future__ import annotations

import glob
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .config import Config
from .course import Course
from .keypoints import ANKLES, gait_confidence, reference_progress
from .measure import Observation, Person

if TYPE_CHECKING:
    from .trace import TrialTrace

log = logging.getLogger("pose")

CLOCK_SKEW_LIMIT_S = 1.0
ANKLE_MARK_S = 0.5
PREVIEW_JPEG_QUALITY = 70
CAMERA_BY_ID = "/dev/v4l/by-id/*-video-index0"
REOPEN_AFTER_S = 1.0
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Camera:
    """Reads frames continuously in a thread and keeps only the newest one with its capture time."""

    def __init__(self, index: int, video: str = "", rotate: int = 0) -> None:
        self._video = video
        self._rotation = None if video else ROTATIONS[rotate]
        if video:
            self._cap = cv2.VideoCapture(video)
            self._video_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        else:
            self._index = index
            self._cap = self._open_camera()
        if not self._cap.isOpened():
            raise RuntimeError(f"camera {video or index} failed to open")
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._seq = 0
        self._driver_clock: bool | None = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def latest(self) -> tuple[int, float, np.ndarray | None]:
        with self._lock:
            return self._seq, self._t, self._frame

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2)
        self._cap.release()

    def _open_camera(self) -> cv2.VideoCapture:
        """Opens the USB camera by its stable name when there is one: after a USB reset (a power dip) it can come
        back under another /dev/videoN, and CAMERA_INDEX would then point at nothing."""
        named = sorted(glob.glob(CAMERA_BY_ID))
        cap = cv2.VideoCapture(named[0] if named else self._index, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _reopen(self) -> None:
        self._cap.release()
        self._cap = self._open_camera()
        self._driver_clock = None
        log.warning("camera reopened (%s)", "ok" if self._cap.isOpened() else "not found yet")

    def _capture_time(self, read_at: float) -> float:
        if self._video:
            return read_at
        driver = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if self._driver_clock is None:
            self._driver_clock = driver > 0 and abs(driver - read_at) < CLOCK_SKEW_LIMIT_S
            log.info("capture timestamps from %s", "camera driver" if self._driver_clock else "read time")
        return driver if self._driver_clock else read_at

    def _loop(self) -> None:
        next_due = time.monotonic()
        failed_since: float | None = None
        while self._running:
            if self._video:
                next_due += 1.0 / self._video_fps
                time.sleep(max(0.0, next_due - time.monotonic()))
            ok, frame = self._cap.read()
            read_at = time.monotonic()
            if not ok:
                if self._video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if failed_since is None:
                    failed_since = read_at
                    log.error("camera read failed")
                elif read_at - failed_since >= REOPEN_AFTER_S:
                    self._reopen()
                    failed_since = time.monotonic()
                time.sleep(0.5)
                continue
            if failed_since is not None:
                log.info("camera frames again")
                failed_since = None
            t = self._capture_time(read_at)
            if self._rotation is not None:
                frame = cv2.rotate(frame, self._rotation)
            with self._lock:
                self._frame, self._t, self._seq = frame, t, self._seq + 1


@dataclass(frozen=True)
class Detection:
    """One person the model found in a frame, also the ones too small to count (kept=False, no progress)."""

    box: tuple[float, float, float, float]
    kept: bool
    progress: float | None
    source: str | None
    score: float
    ankles: tuple[tuple[int, int], ...]


class PoseEstimator:
    def __init__(self, config: Config) -> None:
        from ultralytics import YOLO

        self._config = config
        self.course = config.course
        self._model = YOLO(str(config.model_path), task="pose")
        self._model.predict(np.zeros((480, 640, 3), dtype=np.uint8), imgsz=config.image_size, verbose=False)
        self._ankles: tuple[float, list[tuple[int, int]]] = (0.0, [])
        self.detections: tuple[Detection, ...] = ()
        log.info("model ready: %s imgsz=%s", Path(config.model_path).name, config.image_size)

    def observe(self, frame: np.ndarray, t: float) -> Observation:
        height, width = frame.shape[:2]
        result = self._model.predict(frame, imgsz=self._config.image_size, conf=self._config.detection_conf,
                                     verbose=False)[0]

        def progress(x: float, y: float) -> float:
            return self.course.progress(x, y, width, height)

        persons: list[Person] = []
        detections: list[Detection] = []
        if result.boxes is not None and result.keypoints is not None:
            boxes = result.boxes.xyxy.tolist()
            scores = result.boxes.conf.tolist()
            points = result.keypoints.xy.tolist()
            confs = result.keypoints.conf.tolist() if result.keypoints.conf is not None else None
            self._ankles = (t, ankle_pixels(points))
            for i, (x1, y1, x2, y2) in enumerate(boxes):
                ankles = tuple((round(points[i][j][0]), round(points[i][j][1])) for j in ANKLES)
                if (y2 - y1) < self._config.min_person_height * height:
                    detections.append(Detection((x1, y1, x2, y2), False, None, None, scores[i], ankles))
                    continue
                conf = confs[i] if confs is not None else [1.0] * 17
                value, source = reference_progress(points[i], conf, (x1, y1, x2, y2), progress=progress,
                                                   ankle_conf=self._config.ankle_conf)
                persons.append(Person(progress=value, source=source, conf=gait_confidence(conf), height=y2 - y1,
                                      left=x1, right=x2))
                detections.append(Detection((x1, y1, x2, y2), True, value, source, scores[i], ankles))
        self.detections = tuple(detections)
        return Observation(t=t, persons=tuple(persons))

    def use_course(self, course: Course) -> None:
        self.course = course

    def recent_ankles(self, t: float) -> list[tuple[int, int]]:
        seen_at, ankles = self._ankles
        return ankles if abs(t - seen_at) <= ANKLE_MARK_S else []

    def save_check_image(self, frame: np.ndarray, path: Path) -> None:
        result = self._model.predict(frame, imgsz=self._config.image_size, conf=self._config.detection_conf,
                                     verbose=False)[0]
        ankles = ankle_pixels(result.keypoints.xy.tolist()) if result.keypoints is not None else []
        cv2.imwrite(str(path), draw_course(frame, self.course, ankles))


def ankle_pixels(points: list[list[list[float]]]) -> list[tuple[int, int]]:
    return [(round(person[j][0]), round(person[j][1])) for person in points for j in ANKLES]


def draw_course(frame: np.ndarray, course: Course, ankles: list[tuple[int, int]],
                warning: str | None = None) -> np.ndarray:
    image = frame.copy()
    height, width = image.shape[:2]
    for (a, b), color in zip(course.pixels(width, height), ((0, 200, 0), (0, 0, 255))):
        ends = across_frame(a, b, width, height)
        if ends is not None:
            cv2.line(image, ends[0], ends[1], color, 1)
        cv2.line(image, a, b, color, 3)
    for point in ankles:
        cv2.circle(image, point, 5, (0, 255, 255), -1)
    if warning:
        cv2.putText(image, warning, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return image


def across_frame(a: tuple[int, int], b: tuple[int, int], width: int,
                 height: int) -> tuple[tuple[int, int], tuple[int, int]] | None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length == 0:
        return None
    reach = (width + height) * 2 / length
    far_a = (round(a[0] - dx * reach), round(a[1] - dy * reach))
    far_b = (round(b[0] + dx * reach), round(b[1] + dy * reach))
    inside, p, q = cv2.clipLine((0, 0, width, height), far_a, far_b)
    return (p, q) if inside else None


def preview_jpeg(camera: Camera, estimator: PoseEstimator, *, raw: bool = False,
                 warning: str | None = None) -> bytes | None:
    _, t, frame = camera.latest()
    if frame is None:
        return None
    image = frame if raw else draw_course(frame, estimator.course, estimator.recent_ankles(t), warning)
    ok, buffer = cv2.imencode(".jpg", image,
                              [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])
    return buffer.tobytes() if ok else None


class PoseLoop:
    """Runs inference on the newest camera frame at most max_fps times a second, only while started."""

    def __init__(self, camera: Camera, estimator: PoseEstimator, max_fps: float,
                 on_observation: Callable[[Observation], None], trace: TrialTrace | None = None) -> None:
        self._trace = trace
        self._camera = camera
        self._estimator = estimator
        self._interval = 1.0 / max_fps
        self._on_observation = on_observation
        self._active = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="pose", daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._active.is_set()

    def start(self, label: str) -> None:
        if self._trace is not None:
            self._trace.open(label)
        self._active.set()

    def stop(self) -> None:
        if self._active.is_set() and self._trace is not None:
            self._trace.close()
        self._active.clear()

    def _loop(self) -> None:
        last_seq = -1
        next_due = time.monotonic()
        while True:
            self._active.wait()
            delay = next_due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            next_due = max(next_due + self._interval, time.monotonic())
            seq, t, frame = self._camera.latest()
            if frame is None or seq == last_seq or not self._active.is_set():
                continue
            last_seq = seq
            try:
                observation = self._estimator.observe(frame, t)
            except Exception:
                log.exception("pose inference failed")
                continue
            if self._trace is not None:
                self._trace.write(frame, t, self._estimator.course, self._estimator.detections)
            self._on_observation(observation)
