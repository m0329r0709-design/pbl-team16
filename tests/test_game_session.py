import random
import unittest

from facerunner.game.config import DifficultyParams
from facerunner.game.session import (
    ENEMY_SIZE,
    FIELD_HEIGHT,
    GameSession,
    format_score,
)
from facerunner.vision.face_control import FaceResult


class _LimitedRng:
    """uniform の呼び出し回数を制限するテスト用の乱数モック。"""

    def __init__(self, limit: int) -> None:
        self.calls = 0
        self._limit = limit

    def uniform(self, a: float, b: float) -> float:
        self.calls += 1
        if self.calls > self._limit:
            raise RuntimeError("spawn loop exceeded call limit")
        return 0.0


class _ConstantRng:
    """常に固定の y 座標を返すテスト用の乱数モック。"""

    def __init__(self, value: float) -> None:
        self._value = value

    def uniform(self, a: float, b: float) -> float:
        return self._value


class TestGameSession(unittest.TestCase):
    """REQ-003/004/005/008/009/010: ゲームセッションの更新を確認する。"""

    def setUp(self):
        params = DifficultyParams(
            scroll_speed=0.5,
            spawn_interval=2.0,
            enemy_speed=0.3,
        )
        self.session = GameSession(params, rng=random.Random(23))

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

    def test_REQ_003_face_lost_after_thirty_30fps_frames(self):
        """REQ-003 AC-003-3: 30fps相当の30フレームで1秒後に停止する。"""
        face = FaceResult(False, None, (0, 0))

        for _ in range(29):
            self.session.update(1 / 30, face)
            self.assertFalse(self.session.is_face_lost)

        score_before_last = self.session.score
        scroll_before_last = self.session.scroll_offset

        self.session.update(1 / 30, face)

        self.assertTrue(self.session.is_face_lost)
        self.assertEqual(self.session.score, score_before_last)
        self.assertEqual(self.session.scroll_offset, scroll_before_last)

    def test_REQ_003_face_lost_after_sixty_60fps_frames(self):
        """REQ-003 AC-003-3: 60fps相当の60フレームで1秒後に停止する。"""
        face = FaceResult(False, None, (0, 0))

        for _ in range(59):
            self.session.update(1 / 60, face)
            self.assertFalse(self.session.is_face_lost)

        score_before_last = self.session.score
        scroll_before_last = self.session.scroll_offset

        self.session.update(1 / 60, face)

        self.assertTrue(self.session.is_face_lost)
        self.assertEqual(self.session.score, score_before_last)
        self.assertEqual(self.session.scroll_offset, scroll_before_last)

    def test_REQ_003_face_lost_with_large_timestamp_deltas(self):
        """REQ-003 AC-003-3: 大きな時刻から計算した差分でも1秒後に停止する。"""
        face = FaceResult(False, None, (0, 0))
        timestamps = [
            1_000_000.0 + i / 30
            for i in range(31)
        ]

        for i in range(29):
            self.session.update(timestamps[i + 1] - timestamps[i], face)
            self.assertFalse(self.session.is_face_lost)

        score_before_last = self.session.score
        scroll_before_last = self.session.scroll_offset

        self.session.update(timestamps[30] - timestamps[29], face)

        self.assertTrue(self.session.is_face_lost)
        self.assertEqual(self.session.score, score_before_last)
        self.assertEqual(self.session.scroll_offset, scroll_before_last)

    def test_REQ_010_score_after_three_30fps_frames(self):
        """REQ-010 AC-010-2: 30fps相当の3フレームで0.1と表示する。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        for _ in range(3):
            self.session.update(1 / 30, face)

        self.assertEqual(format_score(self.session.score), "0.1")

    def test_REQ_010_score_after_six_60fps_frames(self):
        """REQ-010 AC-010-2: 60fps相当の6フレームで0.1と表示する。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        for _ in range(6):
            self.session.update(1 / 60, face)

        self.assertEqual(format_score(self.session.score), "0.1")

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

    def test_REQ_009_enemy_does_not_spawn_before_interval(self):
        """REQ-009: 出現間隔に達する前は敵が出現しない。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        self.session.update(1.9, face)

        self.assertEqual(self.session.enemies, [])

    def test_REQ_009_enemy_spawns_at_right_edge_after_interval(self):
        """REQ-009 AC-009-1: 出現間隔に達すると画面右端(x=800)に生成され、同フレームで左へ移動する。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        self.session.update(2.0, face)

        enemies = self.session.enemies

        self.assertEqual(len(enemies), 1)
        # x=800 に生成されたあと、同じ update(2.0) 内で 0.3 * 800 * 2.0 = 480 移動する。
        self.assertAlmostEqual(enemies[0].x, 320.0)
        self.assertAlmostEqual(
            enemies[0].y,
            random.Random(23).uniform(-ENEMY_SIZE, FIELD_HEIGHT),
        )
        self.assertEqual(enemies[0].w, 40)
        self.assertEqual(enemies[0].h, 40)

    def test_REQ_009_enemy_spawn_y_covers_top_and_bottom_overflow_within_range(self):
        """REQ-009 AC-009-1: 固定シードで敵の出現yが[-ENEMY_SIZE, FIELD_HEIGHT]に収まり上下にはみ出す敵も出る。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=1.0,
            enemy_speed=1.0,
        )
        session = GameSession(params, rng=random.Random(42))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        spawned_ys = []
        for _ in range(50):
            session.update(1.0, face)
            self.assertEqual(len(session.enemies), 1)
            spawned_ys.append(session.enemies[0].y)

        self.assertTrue(
            all(-ENEMY_SIZE <= y <= FIELD_HEIGHT for y in spawned_ys)
        )
        self.assertTrue(any(y < 0 for y in spawned_ys))
        self.assertTrue(any(y > FIELD_HEIGHT - ENEMY_SIZE for y in spawned_ys))

    def test_REQ_009_top_and_bottom_edge_player_collides_with_overflowing_enemy(self):
        """REQ-009 AC-009-1: 上下の端にいるプレイヤーがはみ出して出現した敵とも接触する。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        top_session = GameSession(params, rng=_ConstantRng(-20.0))
        top_session.update(1.0, FaceResult(True, (0, 0, 10, 10), (0, -1)))
        self.assertEqual(top_session.player.y, 0)
        top_session.update(86.5, FaceResult(True, (0, 0, 10, 10), (0, 0)))
        self.assertEqual(top_session.life, 2)

        bottom_session = GameSession(params, rng=_ConstantRng(430.0))
        bottom_session.update(1.0, FaceResult(True, (0, 0, 10, 10), (0, 1)))
        self.assertEqual(bottom_session.player.y, FIELD_HEIGHT - bottom_session.player.h)
        bottom_session.update(86.5, FaceResult(True, (0, 0, 10, 10), (0, 0)))
        self.assertEqual(bottom_session.life, 2)

    def test_REQ_009_enemy_moves_left_at_configured_speed(self):
        """REQ-009 AC-009-2: 敵が設定された速度で左方向へ移動する。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        self.session.update(2.0, face)
        self.session.update(0.5, face)

        enemies = self.session.enemies

        self.assertEqual(len(enemies), 1)
        self.assertAlmostEqual(enemies[0].x, 200.0)

    def test_REQ_009_enemy_spawns_at_each_interval(self):
        """REQ-009: 出現間隔ごとに敵が追加される。"""
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        self.session.update(1.0, face)
        self.session.update(1.0, face)
        self.session.update(1.0, face)
        self.session.update(1.0, face)

        enemies = self.session.enemies

        self.assertEqual(len(enemies), 2)
        self.assertAlmostEqual(enemies[0].x, 80.0)
        self.assertAlmostEqual(enemies[1].x, 560.0)

    def test_REQ_009_enemy_disappears_after_leaving_left_edge(self):
        """REQ-009 AC-009-2: 敵が画面左端から完全に出ると消滅する。"""
        params = DifficultyParams(
            scroll_speed=0.5,
            spawn_interval=10.0,
            enemy_speed=0.3,
        )
        session = GameSession(params, rng=random.Random(23))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(9.0, face)
        session.update(1.0, face)
        self.assertEqual(len(session.enemies), 1)
        self.assertAlmostEqual(session.enemies[0].x, 560.0)

        # x=-40 (x+w=0) の時点ではまだ画面左端に接しているため消えない。
        session.update(2.5, face)
        self.assertEqual(len(session.enemies), 1)
        self.assertAlmostEqual(session.enemies[0].x, -40.0)

        # 左端から完全に出ると (x+w<0) 消滅する。
        session.update(0.1, face)

        self.assertEqual(session.enemies, [])

    def test_REQ_009_enemy_moves_on_spawn_frame_normal_difficulty(self):
        """REQ-009 AC-009-1/AC-009-2: 難易度「ふつう」で出現したフレームに新しい敵も移動する。"""
        params = DifficultyParams(
            scroll_speed=0.20,
            spawn_interval=2.0,
            enemy_speed=0.30,
        )
        session = GameSession(params, rng=random.Random(23))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        for _ in range(19):
            session.update(0.1, face)
            self.assertEqual(session.enemies, [])

        session.update(0.1, face)

        enemies = session.enemies
        self.assertEqual(len(enemies), 1)
        self.assertAlmostEqual(enemies[0].x, 776.0)

    def test_REQ_009_zero_dt_with_tiny_spawn_interval_does_not_spawn(self):
        """REQ-009 AC-009-1: 極小の出現間隔でも経過時間ゼロの初回更新では敵が出現せず戻る。"""
        params = DifficultyParams(
            scroll_speed=0.20,
            spawn_interval=1e-12,
            enemy_speed=0.30,
        )
        rng = _LimitedRng(limit=10)
        session = GameSession(params, rng=rng)
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(0.0, face)

        self.assertEqual(rng.calls, 0)
        self.assertEqual(session.enemies, [])

    def test_REQ_009_tiny_spawn_interval_terminates_after_exact_elapsed(self):
        """REQ-009 AC-009-1: 極小の出現間隔で経過時間が間隔と等しいとき1体だけ出現して終了する。"""
        params = DifficultyParams(
            scroll_speed=0.20,
            spawn_interval=1e-12,
            enemy_speed=0.30,
        )
        rng = _LimitedRng(limit=10)
        session = GameSession(params, rng=rng)
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(1e-12, face)

        self.assertEqual(rng.calls, 1)
        self.assertEqual(len(session.enemies), 1)

    def test_REQ_009_remaining_spawn_time_carries_over(self):
        """REQ-009 AC-009-1: 出現間隔を超過して余った時間が次の出現判定に引き継がれる。"""
        params = DifficultyParams(
            scroll_speed=0.20,
            spawn_interval=2.0,
            enemy_speed=0.30,
        )
        session = GameSession(params, rng=random.Random(23))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(1.5, face)
        self.assertEqual(session.enemies, [])

        # 累計2.5秒で1体目が出現し、余り0.5秒が引き継がれる。
        session.update(1.0, face)
        self.assertEqual(len(session.enemies), 1)
        self.assertAlmostEqual(session.enemies[0].x, 560.0)

        # 0.5 + 1.4 = 1.9秒ではまだ2体目は出現しない。
        session.update(1.4, face)
        self.assertEqual(len(session.enemies), 1)

        # 1.9 + 0.1 = 2.0秒に達した時点で2体目が出現し、同フレームで移動する。
        session.update(0.1, face)
        self.assertEqual(len(session.enemies), 2)
        self.assertAlmostEqual(session.enemies[0].x, 200.0)
        self.assertAlmostEqual(session.enemies[1].x, 776.0)

    def test_REQ_004_collision_reduces_life_by_one_and_keeps_enemy(self):
        """REQ-004 AC-004-2: 敵と衝突するとライフが1減り無敵になり、敵は消えない。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(87.5, face)

        self.assertEqual(session.life, 2)
        self.assertTrue(session.is_invincible)
        self.assertFalse(session.is_game_over)
        self.assertEqual(len(session.enemies), 1)

    def test_REQ_004_edge_touch_does_not_reduce_life(self):
        """REQ-004 AC-004-2: 敵と辺が接するだけでは衝突せずライフが減らない。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        session = GameSession(params, rng=_ConstantRng(161.0))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(87.5, face)

        self.assertEqual(len(session.enemies), 1)
        self.assertEqual(session.life, 3)
        self.assertFalse(session.is_invincible)
        self.assertTrue(session.player_visible)

    def test_REQ_004_multiple_overlapping_enemies_reduce_life_once(self):
        """REQ-004 AC-004-2: 1回の更新で複数の敵と重なってもライフは1しか減らない。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=0.5,
            enemy_speed=0.875,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(1.0, face)

        self.assertEqual(len(session.enemies), 2)
        self.assertEqual(session.life, 2)
        self.assertTrue(session.is_invincible)

    def test_REQ_004_invincibility_lasts_two_seconds_and_ends(self):
        """REQ-004 AC-004-3: 衝突後2秒間は再接触でライフが減らず、2秒経過で再度減る。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(87.5, face)
        self.assertEqual(session.life, 2)
        self.assertTrue(session.is_invincible)

        for _ in range(19):
            session.update(0.1, face)
            self.assertTrue(session.is_invincible)
            self.assertEqual(session.life, 2)

        session.update(0.1, face)
        self.assertEqual(session.life, 1)
        self.assertTrue(session.is_invincible)

    def test_REQ_004_invincibility_ends_after_sixty_30fps_frames(self):
        """REQ-004 AC-004-3: 30fps相当の60フレーム(2秒)で無敵時間が終了し再接触する。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(87.5, face)
        self.assertEqual(session.life, 2)

        for _ in range(59):
            session.update(1 / 30, face)
            self.assertTrue(session.is_invincible)
            self.assertEqual(session.life, 2)

        session.update(1 / 30, face)
        self.assertEqual(session.life, 1)
        self.assertTrue(session.is_invincible)

    def test_REQ_004_player_blinks_during_invincibility(self):
        """REQ-004 AC-004-3: 無敵時間中は0.2秒周期で点滅し、終了後は表示に戻る。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=10.0,
            enemy_speed=0.0875,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        self.assertTrue(session.player_visible)

        session.update(10.0, face)
        self.assertTrue(session.is_invincible)
        self.assertTrue(session.player_visible)

        expected_phases = [
            True,   # 0.05s
            False,  # 0.10s
            False,  # 0.15s
            True,   # 0.20s
        ]
        observed = []
        for step in range(1, 40):
            session.update(0.05, face)
            self.assertTrue(session.is_invincible)
            observed.append(session.player_visible)
            if step <= 4:
                self.assertEqual(session.player_visible, expected_phases[step - 1])

        self.assertIn(False, observed)
        self.assertIn(True, observed)
        self.assertEqual(observed[-1], False)

        session.update(0.05, face)
        self.assertFalse(session.is_invincible)
        self.assertTrue(session.player_visible)
        self.assertEqual(session.life, 2)

    def test_REQ_003_REQ_004_invincibility_pauses_during_face_lost(self):
        """REQ-003/004: 顔未検出で停止している間は無敵時間の残りも減らない。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        detected_face = FaceResult(True, (0, 0, 10, 10), (0, 0))
        lost_face = FaceResult(False, None, (0, 0))

        session.update(87.5, detected_face)
        self.assertEqual(session.life, 2)
        self.assertTrue(session.is_invincible)

        session.update(1.0, lost_face)
        session.update(3.0, lost_face)
        self.assertTrue(session.is_face_lost)
        self.assertTrue(session.is_invincible)
        self.assertEqual(session.life, 2)

        session.update(1.9, detected_face)
        self.assertFalse(session.is_face_lost)
        self.assertTrue(session.is_invincible)
        self.assertEqual(session.life, 2)

        session.update(0.1, detected_face)
        self.assertEqual(session.life, 1)

    def test_REQ_005_game_over_when_life_reaches_zero_and_stops_updates(self):
        """REQ-005 AC-005-1: ライフが0になるとゲームオーバーになり、以降は進行しない。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=87.5,
            enemy_speed=0.01,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        still_face = FaceResult(True, (0, 0, 10, 10), (0, 0))

        session.update(87.5, still_face)
        self.assertEqual(session.life, 2)
        self.assertFalse(session.is_game_over)

        session.update(2.0, still_face)
        self.assertEqual(session.life, 1)
        self.assertFalse(session.is_game_over)

        session.update(2.0, still_face)
        self.assertEqual(session.life, 0)
        self.assertTrue(session.is_game_over)

        score_at_game_over = session.score
        player_at_game_over = session.player
        enemies_at_game_over = [(e.x, e.y, e.w, e.h) for e in session.enemies]
        scroll_at_game_over = session.scroll_offset

        session.update(1.0, FaceResult(True, (0, 0, 10, 10), (1, 1)))
        session.update(2.0, FaceResult(False, None, (0, 0)))

        self.assertEqual(session.life, 0)
        self.assertTrue(session.is_game_over)
        self.assertEqual(session.score, score_at_game_over)
        self.assertEqual(session.player, player_at_game_over)
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in session.enemies],
            enemies_at_game_over,
        )
        self.assertEqual(session.scroll_offset, scroll_at_game_over)
        self.assertFalse(session.is_face_lost)

    def test_REQ_003_REQ_010_face_undetected_under_one_second_advances_world_and_collision(self):
        """REQ-003 AC-003-3/REQ-010 AC-010-2: 未検出1秒未満はプレイヤー移動だけ止まり、敵・背景・スコア・衝突判定は進む。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=0.5,
            enemy_speed=1.75,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))

        session.update(0.5, FaceResult(False, None, (1, 1)))

        self.assertFalse(session.is_face_lost)
        self.assertEqual(
            (session.player.x, session.player.y, session.player.w, session.player.h),
            (80, 201, 48, 48),
        )
        self.assertAlmostEqual(session.score, 0.5)
        self.assertAlmostEqual(session.scroll_offset, 80.0)
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in session.enemies],
            [(100.0, 201.0, 40, 40)],
        )
        self.assertEqual(session.life, 2)
        self.assertTrue(session.is_invincible)

        session.update(0.4, FaceResult(False, None, (-1, -1)))

        self.assertFalse(session.is_face_lost)
        self.assertEqual(
            (session.player.x, session.player.y, session.player.w, session.player.h),
            (80, 201, 48, 48),
        )
        self.assertAlmostEqual(session.score, 0.9)
        self.assertAlmostEqual(session.scroll_offset, 144.0)
        self.assertEqual(session.enemies, [])

    def test_REQ_003_REQ_010_face_lost_pauses_enemies_and_collision(self):
        """REQ-003 AC-003-3/REQ-010 AC-010-3: 未検出1秒以上で敵の出現・移動・衝突判定・背景・スコアがすべて止まる。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=1.0,
            enemy_speed=0.84,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        detected_face = FaceResult(True, (0, 0, 10, 10), (0, 0))
        lost_face = FaceResult(False, None, (0, 0))

        session.update(1.0, detected_face)
        enemies_before_pause = [(e.x, e.y, e.w, e.h) for e in session.enemies]
        player_before_pause = (
            session.player.x,
            session.player.y,
            session.player.w,
            session.player.h,
        )

        self.assertEqual(enemies_before_pause, [(128.0, 201.0, 40, 40)])
        self.assertEqual(session.life, 3)
        self.assertFalse(session.is_invincible)

        session.update(1.0, lost_face)
        session.update(2.0, lost_face)

        self.assertTrue(session.is_face_lost)
        self.assertAlmostEqual(session.score, 1.0)
        self.assertAlmostEqual(session.scroll_offset, 160.0)
        self.assertEqual(session.life, 3)
        self.assertFalse(session.is_invincible)
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in session.enemies],
            enemies_before_pause,
        )
        self.assertEqual(
            (session.player.x, session.player.y, session.player.w, session.player.h),
            player_before_pause,
        )

    def test_REQ_003_REQ_010_face_lost_requires_consecutive_one_second(self):
        """REQ-003 AC-003-3: 1秒未満の未検出後に再検出されると未検出時間がリセットされる。"""
        detected_face = FaceResult(True, (0, 0, 10, 10), (0, 0))
        lost_face = FaceResult(False, None, (0, 0))

        self.session.update(0.7, lost_face)
        self.assertFalse(self.session.is_face_lost)

        self.session.update(0.1, detected_face)
        self.assertFalse(self.session.is_face_lost)

        self.session.update(0.7, lost_face)
        self.assertFalse(self.session.is_face_lost)
        self.assertAlmostEqual(self.session.score, 1.5)

        self.session.update(0.3, lost_face)
        self.assertTrue(self.session.is_face_lost)
        self.assertAlmostEqual(self.session.score, 1.5)

    def test_REQ_003_REQ_010_resume_continues_from_paused_state(self):
        """REQ-003 AC-003-8/REQ-010 AC-010-3: 再検出で停止時点の状態と出現タイマーから進行を再開する。"""
        params = DifficultyParams(
            scroll_speed=0.2,
            spawn_interval=2.0,
            enemy_speed=0.3,
        )
        session = GameSession(params, rng=_ConstantRng(201.0))
        lost_face = FaceResult(False, None, (0, 0))

        session.update(1.5, FaceResult(True, (0, 0, 10, 10), (1, 0)))
        self.assertEqual(
            (session.player.x, session.player.y, session.player.w, session.player.h),
            (680.0, 201.0, 48, 48),
        )
        self.assertAlmostEqual(session.score, 1.5)
        self.assertAlmostEqual(session.scroll_offset, 240.0)
        self.assertEqual(session.enemies, [])

        session.update(1.0, lost_face)
        session.update(3.0, lost_face)
        self.assertTrue(session.is_face_lost)

        session.update(0.4, FaceResult(True, (0, 0, 10, 10), (0, -1)))
        self.assertFalse(session.is_face_lost)
        self.assertAlmostEqual(session.score, 1.9)
        self.assertEqual(
            (session.player.x, session.player.y, session.player.w, session.player.h),
            (680.0, 41.0, 48, 48),
        )
        self.assertAlmostEqual(session.scroll_offset, 304.0)
        self.assertEqual(session.enemies, [])

        session.update(0.1, FaceResult(True, (0, 0, 10, 10), (0, 0)))
        self.assertAlmostEqual(session.score, 2.0)
        self.assertAlmostEqual(session.scroll_offset, 320.0)
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in session.enemies],
            [(776.0, 201.0, 40, 40)],
        )

        session.update(1.0, lost_face)
        session.update(1.0, lost_face)
        self.assertTrue(session.is_face_lost)
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in session.enemies],
            [(776.0, 201.0, 40, 40)],
        )

        session.update(0.5, FaceResult(True, (0, 0, 10, 10), (0, 0)))
        self.assertFalse(session.is_face_lost)
        self.assertAlmostEqual(session.score, 2.5)
        self.assertAlmostEqual(session.scroll_offset, 400.0)
        self.assertEqual(
            [(e.x, e.y, e.w, e.h) for e in session.enemies],
            [(656.0, 201.0, 40, 40)],
        )


class TestFormatScore(unittest.TestCase):
    """REQ-010: スコアの表示形式を確認する。"""

    def test_REQ_010_format_zero(self):
        """REQ-010: 0を0.0と表示する。"""
        self.assertEqual(format_score(0), "0.0")

    def test_REQ_010_format_truncates_decimal(self):
        """REQ-010: 小数第2位以下を切り捨てる。"""
        self.assertEqual(format_score(12.37), "12.3")

    def test_REQ_010_format_099_truncates(self):
        """REQ-010: 0.099は0.0に切り捨てる。"""
        self.assertEqual(format_score(0.099), "0.0")

    def test_REQ_010_negative_score_raises_error(self):
        """REQ-010: 負のスコアでValueErrorが発生する。"""
        with self.assertRaises(ValueError):
            format_score(-1)


if __name__ == "__main__":
    unittest.main()