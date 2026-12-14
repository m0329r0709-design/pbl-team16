"""T-014/T-030 ゲーム画面描画（DES-010・DES-015）の単体テスト。

対応REQ: REQ-003（AC-003-6）, REQ-004（AC-004-1〜3）,
REQ-008（AC-008-1）, REQ-009, REQ-010（AC-010-2）, REQ-011（AC-011-1）
"""

import unittest

import numpy as np

from facerunner.game.config import DifficultyParams
from facerunner.game.session import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    HUD_HEIGHT,
    GameSession,
)
from facerunner.ui.renderer import (
    CAMERA_PREVIEW_HEIGHT,
    CAMERA_PREVIEW_WIDTH,
    ENEMY_COLOR,
    FACE_BOX_COLOR,
    GROUND_COLOR,
    GROUND_PATTERN_COLOR,
    HUD_BG_COLOR,
    HUD_TEXT_COLOR,
    LIFE_ACTIVE_COLOR,
    LIFE_CIRCLE_CENTERS,
    LIFE_LOST_COLOR,
    PLAYER_COLOR,
    SKY_COLOR,
    render_camera_preview,
    render_field,
)
from facerunner.vision.face_control import FaceResult


class _ConstantRng:
    """常に固定の y 座標を返すテスト用の乱数モック。"""

    def __init__(self, value: float) -> None:
        self._value = value

    def uniform(self, a: float, b: float) -> float:
        return self._value


def _pixel(canvas: np.ndarray, x: int, y: int) -> tuple[int, int, int]:
    """指定座標の画素を (B, G, R) の int タプルで返す。"""
    b, g, r = canvas[y, x]
    return (int(b), int(g), int(r))


class TestRenderEnemyClipping(unittest.TestCase):
    """REQ-009 AC-009-1: プレイ領域の上下にはみ出した敵の描画を確認する。"""

    def test_REQ_009_top_overflow_enemy_not_drawn_in_hud_but_drawn_in_playfield(self):
        """REQ-009 AC-009-1: 上にはみ出した敵はHUDに描かれず、プレイ領域内の部分だけ描かれる。"""
        params = DifficultyParams(
            scroll_speed=0.5,
            spawn_interval=1.0,
            enemy_speed=0.75,
        )
        session = GameSession(params, rng=_ConstantRng(-20.0))
        session.update(1.0, FaceResult(True, (0, 0, 10, 10), (0, 0)))

        canvas = render_field(session)

        hud_region = canvas[0:HUD_HEIGHT, :]
        self.assertFalse(np.any(np.all(hud_region == ENEMY_COLOR, axis=-1)))
        self.assertEqual(_pixel(canvas, 219, 45), ENEMY_COLOR)
        self.assertEqual(_pixel(canvas, 219, 55), ENEMY_COLOR)
        self.assertEqual(_pixel(canvas, 200, 45), SKY_COLOR)

    def test_REQ_009_bottom_overflow_enemy_clipped_at_canvas_bottom(self):
        """REQ-009 AC-009-1: 下にはみ出した敵もエラーにならずプレイ領域内の部分だけ描かれる。"""
        params = DifficultyParams(
            scroll_speed=0.5,
            spawn_interval=1.0,
            enemy_speed=0.75,
        )
        session = GameSession(params, rng=_ConstantRng(430.0))
        session.update(1.0, FaceResult(True, (0, 0, 10, 10), (0, 0)))

        canvas = render_field(session)

        self.assertEqual(canvas.shape, (CANVAS_HEIGHT, CANVAS_WIDTH, 3))
        self.assertEqual(_pixel(canvas, 219, 480), ENEMY_COLOR)
        self.assertEqual(_pixel(canvas, 219, 489), ENEMY_COLOR)


class TestRenderField(unittest.TestCase):
    """REQ-003/004/008/009/010/011: ゲーム画面描画を確認する。"""

    def setUp(self) -> None:
        self.params = DifficultyParams(
            scroll_speed=0.5,
            spawn_interval=1.0,
            enemy_speed=0.75,
        )
        self.session = GameSession(self.params, rng=_ConstantRng(100.0))

    def test_REQ_011_canvas_shape_dtype_and_colors(self):
        """REQ-011 AC-011-1: 800x490のBGR uint8画像を返し、背景とHUDをカラーで描画する。"""
        canvas = render_field(self.session)

        self.assertIsInstance(canvas, np.ndarray)
        self.assertEqual(canvas.shape, (CANVAS_HEIGHT, CANVAS_WIDTH, 3))
        self.assertEqual(canvas.dtype, np.uint8)

        self.assertEqual(_pixel(canvas, 400, 5), HUD_BG_COLOR)
        self.assertEqual(_pixel(canvas, 400, 100), SKY_COLOR)
        self.assertEqual(_pixel(canvas, 400, 480), GROUND_COLOR)
        self.assertGreater(len(set(SKY_COLOR)), 1)
        self.assertGreater(len(set(GROUND_COLOR)), 1)

    def test_REQ_004_hud_displays_life_circles_for_remaining_life(self):
        """REQ-004 AC-004-1/AC-004-2: 残りライフは赤丸、失ったライフは灰丸でHUD左に表示する。"""
        canvas_full = render_field(self.session)
        for cx, cy in LIFE_CIRCLE_CENTERS:
            self.assertEqual(_pixel(canvas_full, cx, cy), LIFE_ACTIVE_COLOR)

        # LIFE ラベル領域に白い文字画素が含まれることを確認する。
        life_label_region = canvas_full[0:HUD_HEIGHT, 0:80]
        self.assertTrue(np.any(np.all(life_label_region == HUD_TEXT_COLOR, axis=-1)))

        # 1回衝突してライフを 3 -> 2 に減らす。
        still_face = FaceResult(True, (0, 0, 10, 10), (0, 0))
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        session.update(87.5, still_face)
        self.assertEqual(session.life, 2)

        canvas_two = render_field(session)
        self.assertEqual(_pixel(canvas_two, *LIFE_CIRCLE_CENTERS[0]), LIFE_ACTIVE_COLOR)
        self.assertEqual(_pixel(canvas_two, *LIFE_CIRCLE_CENTERS[1]), LIFE_ACTIVE_COLOR)
        self.assertEqual(_pixel(canvas_two, *LIFE_CIRCLE_CENTERS[2]), LIFE_LOST_COLOR)

        # さらに2回衝突してライフ0にする。
        session.update(2.0, still_face)
        session.update(2.0, still_face)
        self.assertEqual(session.life, 0)

        canvas_zero = render_field(session)
        for cx, cy in LIFE_CIRCLE_CENTERS:
            self.assertEqual(_pixel(canvas_zero, cx, cy), LIFE_LOST_COLOR)

    def test_REQ_010_hud_renders_score_in_upper_right(self):
        """REQ-010 AC-010-2: HUD右上に0.1秒単位切り捨てのスコアを表示する。"""
        canvas_zero = render_field(self.session)
        right_hud_zero = canvas_zero[0:HUD_HEIGHT, 500:CANVAS_WIDTH]
        self.assertTrue(np.any(np.all(right_hud_zero == HUD_TEXT_COLOR, axis=-1)))

        still_face = FaceResult(True, (0, 0, 10, 10), (0, 0))
        self.session.update(12.34, still_face)
        canvas_1234 = render_field(self.session)
        right_hud_1234 = canvas_1234[0:HUD_HEIGHT, 500:CANVAS_WIDTH]
        self.assertFalse(np.array_equal(right_hud_zero, right_hud_1234))

        # 0.1秒単位切り捨てのため 12.34 と 12.39 の表示は一致する。
        session_1239 = GameSession(self.params, rng=_ConstantRng(100.0))
        session_1239.update(12.39, still_face)
        canvas_1239 = render_field(session_1239)
        right_hud_1239 = canvas_1239[0:HUD_HEIGHT, 500:CANVAS_WIDTH]
        np.testing.assert_array_equal(right_hud_1234, right_hud_1239)

    def test_REQ_008_background_scrolls_left_with_scroll_offset(self):
        """REQ-008 AC-008-1: scroll_offsetの分だけ地面の模様が左へずれて描画される。"""
        canvas_start = render_field(self.session)
        self.assertEqual(_pixel(canvas_start, 20, 445), GROUND_PATTERN_COLOR)
        self.assertEqual(_pixel(canvas_start, 60, 445), GROUND_COLOR)

        # scroll_speed=0.5, dt=0.1 で scroll_offset = 40.0 ピクセル左へ進む。
        self.session.update(0.1, FaceResult(True, (0, 0, 10, 10), (0, 0)))
        self.assertAlmostEqual(self.session.scroll_offset, 40.0)

        canvas_scrolled = render_field(self.session)
        self.assertEqual(_pixel(canvas_scrolled, 20, 445), GROUND_COLOR)
        self.assertEqual(_pixel(canvas_scrolled, 60, 445), GROUND_PATTERN_COLOR)

    def test_REQ_004_player_rendered_at_offset_and_hidden_when_blinking(self):
        """REQ-004 AC-004-3: プレイヤーをHUD下に青い四角で描き、点滅非表示時は描かない。"""
        canvas_initial = render_field(self.session)

        # 初期位置 (80, 201) -> 描画位置 x=[80, 128), y=[241, 289)
        self.assertEqual(_pixel(canvas_initial, 80, 241), PLAYER_COLOR)
        self.assertEqual(_pixel(canvas_initial, 104, 265), PLAYER_COLOR)
        self.assertEqual(_pixel(canvas_initial, 127, 288), PLAYER_COLOR)
        self.assertEqual(_pixel(canvas_initial, 79, 241), SKY_COLOR)
        self.assertEqual(_pixel(canvas_initial, 128, 288), SKY_COLOR)
        self.assertEqual(_pixel(canvas_initial, 104, 240), SKY_COLOR)

        # 衝突させて 0.1 秒進め、player_visible=False（点滅非表示）にする。
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=10.0,
            enemy_speed=0.0875,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        still_face = FaceResult(True, (0, 0, 10, 10), (0, 0))
        session.update(10.0, still_face)
        session.update(0.1, still_face)
        self.assertTrue(session.is_invincible)
        self.assertFalse(session.player_visible)

        canvas_hidden = render_field(session)
        self.assertEqual(_pixel(canvas_hidden, 80, 241), SKY_COLOR)
        self.assertEqual(_pixel(canvas_hidden, 127, 288), SKY_COLOR)

    def test_REQ_009_enemy_rendered_as_purple_diamond(self):
        """REQ-009/REQ-011: 敵をHUD_HEIGHT分ずらした位置に紫のひし形で描く。"""
        # 1.0秒後に x=800 に出現し、0.75 * 800 * 1.0 = 600 移動して x=200, y=100 になる。
        self.session.update(1.0, FaceResult(True, (0, 0, 10, 10), (0, 0)))
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in self.session.enemies],
            [(200.0, 100.0, 40, 40)],
        )

        canvas = render_field(self.session)

        # 描画範囲 x=[200, 240), y=[140, 180) の中心は紫、四隅は空色（ひし形）。
        self.assertEqual(_pixel(canvas, 219, 159), ENEMY_COLOR)
        self.assertEqual(_pixel(canvas, 200, 140), SKY_COLOR)
        self.assertEqual(_pixel(canvas, 239, 140), SKY_COLOR)
        self.assertEqual(_pixel(canvas, 200, 179), SKY_COLOR)
        self.assertEqual(_pixel(canvas, 239, 179), SKY_COLOR)

        # 左端に一部はみ出した敵（x=-20）もエラーなく描画範囲だけ描かれる。
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=1.0,
            enemy_speed=1.025,
        )
        edge_session = GameSession(params, rng=_ConstantRng(100.0))
        edge_session.update(1.0, FaceResult(True, (0, 0, 10, 10), (0, 0)))
        self.assertEqual(len(edge_session.enemies), 1)
        self.assertAlmostEqual(edge_session.enemies[0].x, -20.0)
        canvas_edge = render_field(edge_session)
        self.assertEqual(_pixel(canvas_edge, 10, 159), ENEMY_COLOR)

    def test_REQ_004_render_field_does_not_mutate_session(self):
        """REQ-004/008/009/010: render_fieldはGameSessionの状態を変更しない。"""
        self.session.update(1.0, FaceResult(True, (0, 0, 10, 10), (1, -1)))

        life_before = self.session.life
        score_before = self.session.score
        player_before = (
            self.session.player.x,
            self.session.player.y,
            self.session.player.w,
            self.session.player.h,
        )
        enemies_before = [(e.x, e.y, e.w, e.h) for e in self.session.enemies]
        scroll_before = self.session.scroll_offset
        invincible_before = self.session.is_invincible
        visible_before = self.session.player_visible
        face_lost_before = self.session.is_face_lost
        game_over_before = self.session.is_game_over

        render_field(self.session)

        self.assertEqual(self.session.life, life_before)
        self.assertEqual(self.session.score, score_before)
        self.assertEqual(
            (
                self.session.player.x,
                self.session.player.y,
                self.session.player.w,
                self.session.player.h,
            ),
            player_before,
        )
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in self.session.enemies],
            enemies_before,
        )
        self.assertEqual(self.session.scroll_offset, scroll_before)
        self.assertEqual(self.session.is_invincible, invincible_before)
        self.assertEqual(self.session.player_visible, visible_before)
        self.assertEqual(self.session.is_face_lost, face_lost_before)
        self.assertEqual(self.session.is_game_over, game_over_before)

    def test_REQ_003_render_field_does_not_accept_camera_frame(self):
        """REQ-003 AC-003-6: render_fieldはsessionのみを受け取りカメラ映像を描かない。"""
        camera_frame = np.zeros((300, 400, 3), dtype=np.uint8)
        with self.assertRaises(TypeError):
            render_field(self.session, camera_frame, None)


class TestRenderCameraPreview(unittest.TestCase):
    """REQ-003 AC-003-6: DES-015 カメラプレビュー描画を確認する。"""

    def test_REQ_003_camera_preview_returns_200x150_bgr_uint8(self):
        """REQ-003 AC-003-6: カメラ画像を200x150のBGR uint8画像として返す。"""
        camera_frame = np.zeros((300, 400, 3), dtype=np.uint8)
        camera_frame[:] = (10, 20, 30)

        preview = render_camera_preview(camera_frame, None)

        self.assertIsInstance(preview, np.ndarray)
        self.assertEqual(
            preview.shape,
            (CAMERA_PREVIEW_HEIGHT, CAMERA_PREVIEW_WIDTH, 3),
        )
        self.assertEqual(preview.shape, (150, 200, 3))
        self.assertEqual(preview.dtype, np.uint8)
        self.assertTrue(np.all(preview == (10, 20, 30)))

    def test_REQ_003_face_box_scaled_and_drawn_in_green(self):
        """REQ-003 AC-003-6: 顔枠をプレビューの縮小率に合わせて緑色で描画する。"""
        camera_frame = np.zeros((300, 400, 3), dtype=np.uint8)
        camera_frame[:] = (10, 20, 30)
        face_box = (100, 60, 80, 60)

        preview = render_camera_preview(camera_frame, face_box)

        # 400x300から200x150への縮小率は縦横ともに0.5。
        # 縮小後の顔枠は x=[50, 90], y=[30, 60]。
        self.assertEqual(_pixel(preview, 50, 30), FACE_BOX_COLOR)
        self.assertEqual(_pixel(preview, 90, 60), FACE_BOX_COLOR)
        self.assertEqual(_pixel(preview, 70, 45), (10, 20, 30))

    def test_REQ_003_camera_preview_displayed_without_face_box(self):
        """REQ-003 AC-003-6: 顔未検出でもカメラ画像を表示する。"""
        camera_frame = np.zeros((300, 400, 3), dtype=np.uint8)
        camera_frame[:] = (10, 20, 30)

        preview = render_camera_preview(camera_frame, None)

        self.assertEqual(_pixel(preview, 10, 10), (10, 20, 30))

    def test_REQ_003_render_camera_preview_does_not_mutate_camera_frame(self):
        """REQ-003 AC-003-6: 描画しても入力カメラ画像を変更しない。"""
        for shape in ((300, 400, 3), (CAMERA_PREVIEW_HEIGHT, CAMERA_PREVIEW_WIDTH, 3)):
            camera_frame = np.zeros(shape, dtype=np.uint8)
            camera_frame[:] = (10, 20, 30)
            original = camera_frame.copy()

            preview = render_camera_preview(camera_frame, (20, 20, 40, 40))

            np.testing.assert_array_equal(camera_frame, original)
            self.assertIsNot(preview, camera_frame)

    def test_REQ_003_invalid_camera_frame_raises_value_error(self):
        """REQ-003 AC-003-6: 不正なカメラ画像ではValueErrorを送出する。"""
        invalid_frames = [
            None,
            np.zeros((300, 400), dtype=np.uint8),
            np.zeros((300, 400, 4), dtype=np.uint8),
            np.zeros((300, 400, 3), dtype=np.float32),
            np.zeros((0, 400, 3), dtype=np.uint8),
            np.zeros((300, 0, 3), dtype=np.uint8),
        ]

        for invalid_frame in invalid_frames:
            with self.subTest(invalid_frame=type(invalid_frame)):
                with self.assertRaises(ValueError):
                    render_camera_preview(invalid_frame, None)


if __name__ == "__main__":
    unittest.main()