"""DES-014: launch the game and optionally report its frame rate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication

from facerunner.app.main_window import MainWindow
from facerunner.app.screen_flow import ScreenFlow
from facerunner.game.config import ConfigError, load_difficulty
from facerunner.vision.camera import Camera
from facerunner.vision.face_control import FaceController, FaceDetector, FaceDetectorError


def main(argv: list[str] | None = None) -> int:
    """Start the Qt event loop and return its exit code (REQ-001/003, NFR-001)."""
    parser = argparse.ArgumentParser(description="フェイスランナー")
    parser.add_argument("--measure-fps", action="store_true", help="終了時に平均FPSを表示する")
    args = parser.parse_args(argv)

    try:
        config_path = Path(__file__).resolve().parent / "config" / "difficulty.json"
        params = load_difficulty(config_path)
        detector = FaceDetector()
    except (ConfigError, FaceDetectorError) as error:
        print(error, file=sys.stderr)
        return 1

    camera = Camera()
    controller = FaceController(detector)

    def camera_ready() -> bool:
        return camera.open() and camera.read() is not None

    app = QApplication([sys.argv[0]])
    flow = ScreenFlow(params, camera_ready)
    window = MainWindow(flow, camera, controller)
    window.showFullScreen()
    exit_code = app.exec_()

    if args.measure_fps:
        fps = window.loop_count / window.play_seconds if window.play_seconds > 0 else 0.0
        print(f"{fps:.2f} fps")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
