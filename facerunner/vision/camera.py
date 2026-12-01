"""M1 カメラ入力（DES-001）。

カメラを開く・1フレーム読む・閉じる。読んだ画像は左右反転して返し、
取得できないときは None を返す。例外は送出しない（失敗は戻り値で表す）。
対応REQ: REQ-002（AC-002-1）, REQ-003（AC-003-6, AC-003-7）, REQ-005（AC-005-2）
"""

from __future__ import annotations

import cv2
import numpy as np


def flip_horizontal(frame: np.ndarray) -> np.ndarray:
    """画像を左右反転した新しい配列を返す（入力は変更しない）。REQ-003"""
    return cv2.flip(frame, 1)


class Camera:
    """カメラ1台の取得・反転・解放を扱う（DES-001）。"""

    def __init__(self, device_index: int = 0) -> None:
        self._device_index = device_index
        self._capture = None

    def open(self) -> bool:
        """カメラを開く。開けたら True。すでに開いていれば何もせず True。"""
        if self.is_opened:
            return True
        try:
            capture = cv2.VideoCapture(self._device_index)
            opened = bool(capture.isOpened())
        except Exception:
            return False
        if not opened:
            capture.release()
            return False
        self._capture = capture
        return True

    def read(self) -> np.ndarray | None:
        """1フレーム読み、左右反転した Frame を返す。読めないときは None。"""
        if self._capture is None:
            return None
        try:
            ok, frame = self._capture.read()
        except Exception:
            return None
        if not ok or frame is None:
            return None
        return flip_horizontal(frame)

    def release(self) -> None:
        """カメラを閉じる。開いていなくてもエラーにしない。"""
        if self._capture is None:
            return
        try:
            self._capture.release()
        except Exception:
            pass
        self._capture = None

    @property
    def is_opened(self) -> bool:
        """カメラを開いているとき True。"""
        return self._capture is not None
