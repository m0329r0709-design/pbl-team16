"""M2 顔検出・方向判定（DES-002〜DES-005）。

Haar Cascade で顔を検出し、検出枠の中から操作に使う顔（面積最大）を選び、
映像中央からのずれの方向を判定する。
対応REQ: REQ-003（AC-003-1, AC-003-2, AC-003-4, AC-003-6）, NFR-001
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FaceBox = tuple[int, int, int, int]  # (x, y, w, h)。Frame 上のピクセル座標
Direction = tuple[int, int]  # (dx, dy)。各 -1 / 0 / +1。dx=+1 は右、dy=+1 は下


@dataclass(frozen=True)
class FaceResult:
    """1フレーム分の顔の判定結果（設計書 3.3）。REQ-003"""

    detected: bool  # 顔が1つ以上検出されたか
    box: FaceBox | None  # 操作に使う顔（最大面積）。未検出なら None
    direction: Direction  # 未検出なら (0, 0)


class FaceDetectorError(Exception):
    """顔検出モデルを読み込めないときに送出する（設計書6章）。REQ-003"""


class FaceDetector:
    """Haar Cascade で BGR 画像から顔の検出枠を求める（DES-002）。REQ-003 AC-003-2"""

    def __init__(self, cascade_path: str | None = None,
                 scale_factor: float = 1.1, min_neighbors: int = 3,
                 min_size: tuple[int, int] = (60, 60)) -> None:
        # 既定値は T-007 で AC-003-2（20枚中16枚以上）と NFR-001（15fps以上）を満たすように決めた（設計書 DES-002）
        # 既定パスの取得から分類器の生成までをモデル読み込みとして扱う。
        try:
            if cascade_path is None:
                # cv2.data や haarcascades がない環境では AttributeError になる
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            classifier = cv2.CascadeClassifier(cascade_path)
            failed = classifier.empty()
        except Exception as e:  # 壊れた XML では cv2.error や SystemError になる
            raise FaceDetectorError(f"cannot load face model: {cascade_path}") from e
        if failed:
            raise FaceDetectorError(f"cannot load face model: {cascade_path}")
        self._classifier = classifier
        # 暗い画像でも顔の明暗差が出るように、検出前に CLAHE でコントラストを補正する（DES-002）
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_size = min_size

    def detect(self, frame: np.ndarray) -> list[FaceBox]:
        """顔の検出枠のリスト（順序は不定、画像内に収まる）を返す。顔がなければ空。

        frame は BGR, uint8, (h, w, 3)。形式が違うときは ValueError。
        """
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0):
            raise ValueError("frame must be a non-empty uint8 array of shape (h, w, 3)")
        gray = self._clahe.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        found = self._classifier.detectMultiScale(
            gray, scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors, minSize=self._min_size)
        height, width = gray.shape
        boxes: list[FaceBox] = []
        for x, y, w, h in found:
            x0, y0 = max(int(x), 0), max(int(y), 0)
            x1, y1 = min(int(x) + int(w), width), min(int(y) + int(h), height)
            if x1 > x0 and y1 > y0:
                boxes.append((x0, y0, x1 - x0, y1 - y0))
        return boxes


def select_target(boxes: list[FaceBox]) -> FaceBox | None:
    """面積（w×h）が最大の枠を返す。同面積なら先頭側、空なら None。REQ-003 AC-003-4"""
    best: FaceBox | None = None
    best_area = -1
    for box in boxes:
        area = box[2] * box[3]
        if area > best_area:
            best, best_area = box, area
    return best


def _axis_direction(center: float, length: int, dead_zone: float) -> int:
    """1軸分のずれを -1 / 0 / +1 にする。ちょうど閾値なら 0。"""
    offset = center - length / 2
    if abs(offset) > dead_zone * length:
        return 1 if offset > 0 else -1
    return 0


def judge_direction(box: FaceBox, frame_size: tuple[int, int],
                    dead_zone: float = 0.10) -> Direction:
    """枠の中心と映像中央のずれから (dx, dy) を返す。REQ-003 AC-003-1

    frame_size は (width, height)。幅・高さが 0 以下なら ValueError。
    """
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError(f"frame_size must be positive: {frame_size!r}")
    x, y, w, h = box
    dx = _axis_direction(x + w / 2, width, dead_zone)
    dy = _axis_direction(y + h / 2, height, dead_zone)
    return (dx, dy)


class FaceController:
    """検出・選択・方向判定をまとめ、1フレームの FaceResult を返す（DES-005）。

    状態を持たない（「1秒間連続で未検出」の判定は M3 が行う）。
    対応REQ: REQ-003（AC-003-1, AC-003-4, AC-003-6）
    """

    def __init__(self, detector: FaceDetector) -> None:
        self._detector = detector

    def process(self, frame: np.ndarray) -> FaceResult:
        """Frame から FaceResult を返す。顔がなければ FaceResult(False, None, (0, 0))。

        例外は FaceDetector.detect と同じ（形式の違う画像なら ValueError）。
        """
        box = select_target(self._detector.detect(frame))
        if box is None:
            return FaceResult(False, None, (0, 0))
        height, width = frame.shape[:2]
        return FaceResult(True, box, judge_direction(box, (width, height)))
