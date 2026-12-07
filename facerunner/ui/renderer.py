"""M4 ゲーム画面描画（DES-010）。

GameSession の状態からゲーム画面（背景・プレイヤー・敵・HUD）を
BGR 画像として描画する。状態は変更しない。
対応REQ: REQ-003（AC-003-6）, REQ-004, REQ-008, REQ-009,
REQ-010, REQ-011
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..game.session import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    FIELD_WIDTH,
    HUD_HEIGHT,
    INITIAL_LIFE,
    GameSession,
    format_score,
)

if TYPE_CHECKING:
    from ..vision.face_control import FaceBox

HUD_BG_COLOR = (50, 42, 34)
HUD_TEXT_COLOR = (255, 255, 255)
LIFE_ACTIVE_COLOR = (50, 50, 220)
LIFE_LOST_COLOR = (140, 140, 140)
SKY_COLOR = (235, 206, 135)
GROUND_COLOR = (45, 70, 110)
GROUND_PATTERN_COLOR = (70, 95, 140)
PLAYER_COLOR = (220, 120, 30)
ENEMY_COLOR = (170, 30, 140)

CAMERA_PREVIEW_WIDTH = 200
CAMERA_PREVIEW_HEIGHT = 150
FACE_BOX_COLOR = (0, 255, 0)

GROUND_HEIGHT = 50
GROUND_TILE_WIDTH = 80
GROUND_PATTERN_WIDTH = 40
GROUND_PATTERN_HEIGHT = 12

HUD_FONT = cv2.FONT_HERSHEY_SIMPLEX
HUD_FONT_SCALE = 0.7
HUD_FONT_THICKNESS = 2
HUD_MARGIN_X = 16
LIFE_CIRCLE_RADIUS = 9
LIFE_CIRCLE_CENTERS = tuple(
    (92 + i * 28, HUD_HEIGHT // 2) for i in range(INITIAL_LIFE)
)


def _draw_background(canvas: np.ndarray, scroll_offset: float) -> None:
    """空と scroll_offset に応じて左へスクロールする地面模様を描く。"""
    sky_bottom = CANVAS_HEIGHT - GROUND_HEIGHT
    canvas[HUD_HEIGHT:sky_bottom, :] = SKY_COLOR
    canvas[sky_bottom:CANVAS_HEIGHT, :] = GROUND_COLOR

    shift = int(round(scroll_offset)) % GROUND_TILE_WIDTH
    pattern_bottom = sky_bottom + GROUND_PATTERN_HEIGHT
    for tile_x in range(-shift, FIELD_WIDTH, GROUND_TILE_WIDTH):
        x0 = max(0, tile_x)
        x1 = min(FIELD_WIDTH, tile_x + GROUND_PATTERN_WIDTH)
        if x1 > x0:
            canvas[sky_bottom:pattern_bottom, x0:x1] = GROUND_PATTERN_COLOR


def _draw_player(canvas: np.ndarray, session: GameSession) -> None:
    """player_visible が True のときだけプレイヤーを青い四角で描く。"""
    if not session.player_visible:
        return

    player = session.player
    x0 = int(round(player.x))
    y0 = int(round(player.y)) + HUD_HEIGHT
    x1 = int(round(player.x + player.w)) - 1
    y1 = int(round(player.y + player.h)) + HUD_HEIGHT - 1
    cv2.rectangle(canvas, (x0, y0), (x1, y1), PLAYER_COLOR, thickness=-1)


def _draw_enemies(canvas: np.ndarray, session: GameSession) -> None:
    """各敵を紫のひし形で描く。"""
    for enemy in session.enemies:
        left = int(round(enemy.x))
        top = int(round(enemy.y)) + HUD_HEIGHT
        right = int(round(enemy.x + enemy.w)) - 1
        bottom = int(round(enemy.y + enemy.h)) + HUD_HEIGHT - 1
        cx = (left + right) // 2
        cy = (top + bottom) // 2
        points = np.array(
            [[cx, top], [right, cy], [cx, bottom], [left, cy]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [points], ENEMY_COLOR)


def _draw_hud(canvas: np.ndarray, session: GameSession) -> None:
    """上端の HUD 帯に LIFE と SCORE を ASCII で描く。"""
    canvas[0:HUD_HEIGHT, :] = HUD_BG_COLOR

    cv2.putText(
        canvas,
        "LIFE",
        (HUD_MARGIN_X, 27),
        HUD_FONT,
        HUD_FONT_SCALE,
        HUD_TEXT_COLOR,
        HUD_FONT_THICKNESS,
        cv2.LINE_AA,
    )

    for index, center in enumerate(LIFE_CIRCLE_CENTERS):
        color = LIFE_ACTIVE_COLOR if index < session.life else LIFE_LOST_COLOR
        cv2.circle(canvas, center, LIFE_CIRCLE_RADIUS, color, thickness=-1)

    score_text = f"SCORE {format_score(session.score)}"
    (text_width, text_height), _ = cv2.getTextSize(
        score_text,
        HUD_FONT,
        HUD_FONT_SCALE,
        HUD_FONT_THICKNESS,
    )
    score_x = CANVAS_WIDTH - HUD_MARGIN_X - text_width
    score_y = (HUD_HEIGHT + text_height) // 2
    cv2.putText(
        canvas,
        score_text,
        (score_x, score_y),
        HUD_FONT,
        HUD_FONT_SCALE,
        HUD_TEXT_COLOR,
        HUD_FONT_THICKNESS,
        cv2.LINE_AA,
    )


def _draw_camera_preview(
    canvas: np.ndarray,
    camera_frame: np.ndarray,
    face_box: FaceBox | None,
) -> None:
    """カメラ画像を右下に縮小表示し、顔枠があれば緑色で重ねる。"""
    frame_height, frame_width = camera_frame.shape[:2]

    preview = cv2.resize(
        camera_frame,
        (CAMERA_PREVIEW_WIDTH, CAMERA_PREVIEW_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )

    preview_x = CANVAS_WIDTH - CAMERA_PREVIEW_WIDTH
    preview_y = CANVAS_HEIGHT - CAMERA_PREVIEW_HEIGHT

    canvas[
        preview_y:CANVAS_HEIGHT,
        preview_x:CANVAS_WIDTH,
    ] = preview

    if face_box is not None:
        x, y, w, h = face_box

        scale_x = CAMERA_PREVIEW_WIDTH / frame_width
        scale_y = CAMERA_PREVIEW_HEIGHT / frame_height

        x0 = int(round(x * scale_x))
        y0 = int(round(y * scale_y))
        x1 = int(round((x + w) * scale_x))
        y1 = int(round((y + h) * scale_y))

        cv2.rectangle(
            canvas,
            (preview_x + x0, preview_y + y0),
            (preview_x + x1, preview_y + y1),
            FACE_BOX_COLOR,
            thickness=2,
        )


def render_field(
    session: GameSession,
    camera_frame: np.ndarray | None = None,
    face_box: FaceBox | None = None,
) -> np.ndarray:
    """ゲーム画面とカメラプレビューを描画した BGR 画像を返す。

    session と camera_frame は変更しない。
    カメラ画像は右下に200x150で表示する。
    """
    if camera_frame is not None:
        if (
            not isinstance(camera_frame, np.ndarray)
            or camera_frame.dtype != np.uint8
            or camera_frame.ndim != 3
            or camera_frame.shape[2] != 3
            or camera_frame.shape[0] == 0
            or camera_frame.shape[1] == 0
        ):
            raise ValueError(
                "camera_frame must be a non-empty uint8 array "
                "of shape (h, w, 3)"
            )

    canvas = np.empty((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)

    _draw_background(canvas, session.scroll_offset)
    _draw_player(canvas, session)
    _draw_enemies(canvas, session)
    _draw_hud(canvas, session)

    if camera_frame is not None:
        _draw_camera_preview(canvas, camera_frame, face_box)

    return canvas