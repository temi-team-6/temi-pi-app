from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .course import Course, Line, parse_line

ROOT = Path(__file__).resolve().parent.parent
KEYS = (
    "SERVER", "PI_TOKEN", "CAMERA_INDEX", "CAMERA_ROTATE", "VIDEO_SOURCE", "MODEL_PATH", "IMAGE_SIZE", "DETECTION_CONF",
    "MAX_PROCESS_FPS", "START_LINE", "END_LINE", "COURSE_M", "MIN_PERSON_HEIGHT", "ANKLE_CONF",
    "MIC_DEVICE", "LISTEN", "PREVIEW_PORT", "DEBUG_VIDEO", "LINE_DETECT", "TAPE_HSV_LOW", "TAPE_HSV_HIGH",
    "FLOOR_TOP", "ARDUINO_PORT",
)
HSV = tuple[int, int, int]


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def parse_hsv(text: str) -> HSV:
    values = [int(v) for v in text.split(",")]
    if len(values) != 3:
        raise ValueError(f"an HSV colour is h,s,v (OpenCV: h 0-179, s and v 0-255), got {text!r}")
    return values[0], values[1], values[2]


def parse_imgsz(text: str) -> int | list[int]:
    if "x" in text.lower():
        height, width = text.lower().split("x")
        return [int(height), int(width)]
    return int(text)


@dataclass(frozen=True)
class Config:
    server: str
    pi_token: str
    camera_index: int
    camera_rotate: int
    video_source: str
    model_path: Path
    image_size: int | list[int]
    detection_conf: float
    max_process_fps: float
    start_line: Line
    end_line: Line
    course_m: float
    min_person_height: float
    ankle_conf: float
    mic_device: str
    listen: bool
    preview_port: int | None
    line_detect: bool
    debug_video: bool
    tape_hsv_low: HSV
    tape_hsv_high: HSV
    floor_top: float
    arduino_port: str

    @property
    def course(self) -> Course:
        return Course(self.start_line, self.end_line)

    @property
    def ws_url(self) -> str:
        base = self.server.rstrip("/")
        if base.startswith("https://"):
            base = "wss://" + base[len("https://"):]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://"):]
        return f"{base}/ws/device?token={self.pi_token}"

    @property
    def http_url(self) -> str:
        return self.server.rstrip("/")


def load_config(env_path: Path | None = None) -> Config:
    values = load_env_file(env_path or ROOT / ".env")
    values.update({k: os.environ[k] for k in KEYS if k in os.environ})

    def get(key: str, default: str) -> str:
        return values.get(key, default)

    model_path = Path(get("MODEL_PATH", "models/yolo11s-pose_256x320fp16_ncnn_model"))
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    start_line = parse_line(get("START_LINE", "0.20,0.95,0.80,0.95"))
    end_line = parse_line(get("END_LINE", "0.30,0.60,0.70,0.60"))
    if start_line == end_line:
        raise ValueError("START_LINE and END_LINE must be different lines")
    camera_rotate = int(get("CAMERA_ROTATE", "0"))
    if camera_rotate not in (0, 90, 180, 270):
        raise ValueError("CAMERA_ROTATE must be 0, 90, 180 or 270")
    floor_top = float(get("FLOOR_TOP", "0.35"))
    if not 0.0 <= floor_top < 1.0:
        raise ValueError("FLOOR_TOP must be between 0 and 1")
    token = get("PI_TOKEN", "")
    if not token:
        raise ValueError("PI_TOKEN is empty: set it in .env")
    return Config(
        server=get("SERVER", "http://127.0.0.1:8000"),
        pi_token=token,
        camera_index=int(get("CAMERA_INDEX", "0")),
        camera_rotate=camera_rotate,
        video_source=get("VIDEO_SOURCE", ""),
        model_path=model_path,
        image_size=parse_imgsz(get("IMAGE_SIZE", "256x320")),
        detection_conf=float(get("DETECTION_CONF", "0.25")),
        max_process_fps=float(get("MAX_PROCESS_FPS", "10")),
        start_line=start_line,
        end_line=end_line,
        course_m=float(get("COURSE_M", "4.0")),
        min_person_height=float(get("MIN_PERSON_HEIGHT", "0.12")),
        ankle_conf=float(get("ANKLE_CONF", "0.30")),
        mic_device=get("MIC_DEVICE", ""),
        listen=get("LISTEN", "1") not in ("0", "false", "no"),
        preview_port=int(get("PREVIEW_PORT", "8080") or 0) or None,
        line_detect=get("LINE_DETECT", "0") not in ("0", "false", "no"),
        debug_video=get("DEBUG_VIDEO", "0") not in ("0", "false", "no"),
        tape_hsv_low=parse_hsv(get("TAPE_HSV_LOW", "80,70,60")),
        tape_hsv_high=parse_hsv(get("TAPE_HSV_HIGH", "110,255,255")),
        floor_top=floor_top,
        arduino_port=get("ARDUINO_PORT", ""),
    )
