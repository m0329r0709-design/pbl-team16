"""M2 顔検出・方向判定（DES-003・DES-004）。

検出枠の中から操作に使う顔（面積最大）を選び、映像中央からのずれの方向を判定する。
対応REQ: REQ-003（AC-003-1, AC-003-4）
"""

from __future__ import annotations

from dataclasses import dataclass

FaceBox = tuple[int, int, int, int]  # (x, y, w, h)。Frame 上のピクセル座標
Direction = tuple[int, int]  # (dx, dy)。各 -1 / 0 / +1。dx=+1 は右、dy=+1 は下


@dataclass(frozen=True)
class FaceResult:
    """1フレーム分の顔の判定結果（設計書 3.3）。REQ-003"""

    detected: bool  # 顔が1つ以上検出されたか
    box: FaceBox | None  # 操作に使う顔（最大面積）。未検出なら None
    direction: Direction  # 未検出なら (0, 0)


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
