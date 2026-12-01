import unittest

from facerunner.game.config import DifficultyParams
from facerunner.game.session import GameSession, format_score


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