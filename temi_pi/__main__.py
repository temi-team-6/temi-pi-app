from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import time
from typing import Any

from .config import ROOT, load_config

CHECK_IMAGE = ROOT / "check.jpg"


def check() -> None:
    from .pose import Camera, PoseEstimator

    config = load_config()
    camera = Camera(config.camera_index, config.video_source, config.camera_rotate)
    try:
        estimator = PoseEstimator(config)
        deadline = time.monotonic() + 5
        while camera.latest()[2] is None and time.monotonic() < deadline:
            time.sleep(0.05)
        _, t, frame = camera.latest()
        if frame is None:
            raise SystemExit("no frame from the camera within 5s")
        if config.line_detect:
            from .lines import find_course

            anywhere = find_course(frame, config.tape_hsv_low, config.tape_hsv_high, config.floor_top)
            if anywhere is not None:  # 기준 없이 찾은 선: START_LINE·END_LINE을 정할 때 참고한다
                start_env, end_env = (",".join(f"{v:.4f}" for point in line for v in point)
                                      for line in (anywhere.start, anywhere.end))
                print(f"tape lines anywhere on the floor: START_LINE={start_env} END_LINE={end_env}")
            found = find_course(frame, config.tape_hsv_low, config.tape_hsv_high, config.floor_top, config.course)
            print("tape lines near START_LINE/END_LINE: " + ("not found" if found is None else "found"))
            if found is not None:
                estimator.use_course(found)
        started = time.perf_counter()
        observation = estimator.observe(frame, t)
        elapsed_ms = (time.perf_counter() - started) * 1000
        height, width = frame.shape[:2]
        start, end = estimator.course.pixels(width, height)
        print(f"frame {width}x{height}, inference {elapsed_ms:.0f}ms, persons {len(observation.persons)}")
        print(f"start line {start[0]}-{start[1]}px, end line {end[0]}-{end[1]}px")
        for person in observation.persons:
            print(f"  progress={person.progress:.2f} ({person.source}) height={person.height:.0f}px "
                  f"gait_conf={person.conf:.2f}")
        estimator.save_check_image(frame, CHECK_IMAGE)
        print(f"saved {CHECK_IMAGE}: green = start line, red = end line, yellow = ankles, light blue = other joints")
    finally:
        camera.close()


async def run() -> None:
    from .arduino import ArduinoPad, find_port
    from .lines import CourseTracker
    from .link import DeviceLink
    from .listen import UtteranceListener
    from .pose import Camera, PoseEstimator, PoseLoop, preview_jpeg
    from .preview import PreviewServer
    from .speech import TrialRecorder
    from .trace import TrialTrace
    from .trial import TrialController

    config = load_config()
    loop = asyncio.get_running_loop()
    camera = Camera(config.camera_index, config.video_source, config.camera_rotate)
    listener = UtteranceListener(config.http_url, config.pi_token, config.mic_device, enabled=config.listen)
    preview: PreviewServer | None = None
    tracker: CourseTracker | None = None
    pad: ArduinoPad | None = None
    try:
        estimator = PoseEstimator(config)
        recorder = TrialRecorder(config.http_url, config.pi_token, config.mic_device,
                                 keep_dir=ROOT / "recordings" if config.debug_video else None)
        link = DeviceLink(config.ws_url, lambda message: controller.handle(message))
        trace = TrialTrace(ROOT / "recordings") if config.debug_video else None
        pose = PoseLoop(camera, estimator, config.max_process_fps,
                        lambda obs: loop.call_soon_threadsafe(controller.observe, obs), trace)
        if config.line_detect:
            tracker = CourseTracker(lambda: camera.latest()[2], config.tape_hsv_low, config.tape_hsv_high,
                                    config.floor_top, estimator.use_course, reference=config.course)
            tracker.start(paused=lambda: pose.running)
        def report(type_: str, payload: dict[str, Any]) -> None:
            asyncio.run_coroutine_threadsafe(link.send(type_, payload), loop)

        pad = ArduinoPad(find_port(config.arduino_port), report)
        pad.start()
        def count_people() -> int | None:
            """먼저 찾아간 자리에 어르신이 계신지. 측정 중에는 추론을 겹쳐 돌리지 않는다."""
            _, t, frame = camera.latest()
            if frame is None or pose.running:
                return None
            return len(estimator.observe(frame, t).persons)

        controller = TrialController(config, link.send, pose, recorder, listener, tracker, pad, count_people)
        listener.start()
        if config.preview_port:
            def render(raw: bool) -> bytes | None:
                lost = tracker is not None and tracker.recent() is None
                return preview_jpeg(camera, estimator, raw=raw, warning="TAPE LINES NOT FOUND" if lost else None)

            preview = PreviewServer(config.preview_port, config.pi_token, render, busy=lambda: pose.running)
            preview.start()
        logging.getLogger("main").info("connecting to %s", config.http_url)
        main_task = asyncio.current_task()
        assert main_task is not None
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, main_task.cancel)
        await link.run()
    finally:
        if preview is not None:
            preview.close()
        if tracker is not None:
            tracker.close()
        if pad is not None:
            pad.close()
        listener.close()
        camera.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m temi_pi")
    parser.add_argument("--check", action="store_true", help="grab one frame, run pose once, print what it sees")
    parser.add_argument("--mic-test", type=int, metavar="SECONDS", help="record from the mic and print the level")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.mic_test:
        from .speech import mic_test

        mic_test(load_config().mic_device, args.mic_test)
    elif args.check:
        check()
    else:
        try:
            asyncio.run(run())
        except asyncio.CancelledError:
            pass


if __name__ == "__main__":
    main()
