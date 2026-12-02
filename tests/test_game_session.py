import unittest

from facerunner.game.config import DifficultyParams
from facerunner.game.session import GameSession, format_score
from facerunner.vision.face_control import FaceResult


class TestGameSession(unittest.TestCase):
    """REQ-004: ゲームセッションの初期状態を確認する。"""

    def setUp(self):
        params = DifficultyParams(
            scroll_speed=0.5,
            spawn_interval=2.0,
            enemy_speed=0.3,
        )
        self.session = GameSession(params)

    def test_REQ_004_initial_state(self):
        """REQ-004: 初期ライフ、スコア、敵、プレイヤー位置を確認する。"""
        self.assertEqual(self.session.life, 3)
        self.assertEqual(self.session.score, 0.0)
        self.assertEqual(self.session.enemies, [])
        self.assertEqual(self.session.player.x, 80)
        self.assertEqual(self.session.player.y, 201)
        self.assertEqual(self.session.player.w, 48)
        self.assertEqual(self.session.player.h, 48)

    def test_REQ_004_player_returns_copy(self):
        """REQ-004: 取得したRectを変更しても内部座標が変わらない。"""
        rect = self.session.player
        rect.x = 900

        self.assertEqual(self.session.player.x, 80)

    def test_REQ_003_player_moves_and_scrolls(self):
        """REQ-003/008/010: 顔の方向に移動し、背景とスコアを更新する。"""
        face = FaceResult(True, (0, 0, 10, 10), (1, -1))

        self.session.update(0.5, face)

        self.assertAlmostEqual(self.session.player.x, 280)
        self.assertAlmostEqual(self.session.player.y, 1)
        self.assertAlmostEqual(self.session.scroll_offset, 200)
        self.assertAlmostEqual(self.session.score, 0.5)

    def test_REQ_003_player_stays_inside_field(self):
        """REQ-003: プレイヤーがプレイ領域の外に出ない。"""
        face_left_up = FaceResult(True, (0, 0, 10, 10), (-1, -1))
        self.session.update(2.0, face_left_up)

        self.assertEqual(self.session.player.x, 0)
        self.assertEqual(self.session.player.y, 0)

        face_right_down = FaceResult(True, (0, 0, 10, 10), (1, 1))
        self.session.update(2.0, face_right_down)

        self.assertEqual(self.session.player.x, 752)
        self.assertEqual(self.session.player.y, 402)

    def test_REQ_003_player_stops_when_face_not_detected(self):
        """REQ-003: 顔未検出中はプレイヤーだけ停止する。"""
        face = FaceResult(False, None, (0, 0))

        self.session.update(0.5, face)

        self.assertEqual(self.session.player.x, 80)
        self.assertEqual(self.session.player.y, 201)
        self.assertAlmostEqual(self.session.scroll_offset, 200)
        self.assertAlmostEqual(self.session.score, 0.5)
        self.assertFalse(self.session.is_face_lost)

    def test_REQ_003_face_lost_after_ten_tenths(self):
        """REQ-003 AC-003-3: 未検出時間が1秒に達した10回目で停止する。"""
        face = FaceResult(False, None, (0, 0))

        for _ in range(9):
            self.session.update(0.1, face)
            self.assertFalse(self.session.is_face_lost)

        self.assertAlmostEqual(self.session.score, 0.9)
        self.assertAlmostEqual(self.session.scroll_offset, 360.0)

        self.session.update(0.1, face)

        self.assertTrue(self.session.is_face_lost)
        self.assertAlmostEqual(self.session.score, 0.9)
        self.assertAlmostEqual(self.session.scroll_offset, 360.0)

    def test_REQ_010_score_after_eight_tenths(self):
        """REQ-010 AC-010-2: 0.1秒を8回加算したスコアは0.8と表示する。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        for _ in range(8):
            self.session.update(0.1, face)

        self.assertEqual(format_score(self.session.score), "0.8")

    def test_REQ_003_game_pauses_after_face_lost(self):
        """REQ-003/010: 顔を1秒以上検出できないとゲーム進行が停止する。"""
        face = FaceResult(False, None, (0, 0))

        self.session.update(0.5, face)
        self.session.update(0.5, face)

        self.assertTrue(self.session.is_face_lost)
        self.assertAlmostEqual(self.session.score, 0.5)
        self.assertAlmostEqual(self.session.scroll_offset, 200)

    def test_REQ_003_game_resumes_when_face_detected(self):
        """REQ-003: 顔を再検出するとゲーム進行が再開する。"""
        lost_face = FaceResult(False, None, (0, 0))
        detected_face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        self.session.update(1.0, lost_face)
        self.session.update(0.1, detected_face)

        self.assertFalse(self.session.is_face_lost)
        self.assertAlmostEqual(self.session.score, 0.1)

    def test_REQ_003_negative_dt_raises_error(self):
        """REQ-003: 負の経過時間を指定するとValueErrorが発生する。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        with self.assertRaises(ValueError):
            self.session.update(-0.1, face)


class TestFormatScore(unittest.TestCase):
    """REQ-010: スコアの表示形式を確認する。"""

    def test_REQ_010_format_zero(self):
        """REQ-010: 0を0.0と表示する。"""
        self.assertEqual(format_score(0), "0.0")

    def test_REQ_010_format_truncates_decimal(self):
        """REQ-010: 小数第2位以下を切り捨てる。"""
        self.assertEqual(format_score(12.37), "12.3")

    def test_REQ_010_negative_score_raises_error(self):
        """REQ-010: 負のスコアでValueErrorが発生する。"""
        with self.assertRaises(ValueError):
            format_score(-1)


if __name__ == "__main__":
    unittest.main()