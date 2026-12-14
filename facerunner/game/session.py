from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from typing import TYPE_CHECKING

from .config import DifficultyParams

if TYPE_CHECKING:
    from ..vision.face_control import FaceResult


FIELD_WIDTH = 800
FIELD_HEIGHT = 450
HUD_HEIGHT = 40
CANVAS_WIDTH = 800
CANVAS_HEIGHT = 490
PLAYER_SIZE = 48
ENEMY_SIZE = 40
INITIAL_LIFE = 3

PLAYER_SPEED = 0.5
INVINCIBLE_SECONDS = 2.0
FACE_LOST_SECONDS = 1.0
BLINK_PERIOD = 0.2

# 浮動小数点の微小な誤差を補正する許容値。
TIME_EPSILON = Decimal("0.000000000001")


@dataclass
class Rect:
    """プレイ領域内の矩形。"""

    x: float
    y: float
    w: float
    h: float

    def intersects(self, other: "Rect") -> bool:
        """他の矩形と重なっているかを返す。辺が接するだけならFalse。"""
        return (
            self.x < other.x + other.w
            and self.x + self.w > other.x
            and self.y < other.y + other.h
            and self.y + self.h > other.y
        )


class GameSession:
    """ゲームの進行状態を管理するクラス。"""

    def __init__(
        self,
        params: DifficultyParams,
        rng: random.Random | None = None,
    ) -> None:
        self._params = params
        self._rng = rng if rng is not None else random.Random()

        self._life = INITIAL_LIFE
        self._score = Decimal("0.0")
        self._player = Rect(
            80,
            (FIELD_HEIGHT - PLAYER_SIZE) / 2,
            PLAYER_SIZE,
            PLAYER_SIZE,
        )
        self._enemies: list[Rect] = []
        self._spawn_timer = Decimal("0.0")
        self._scroll_offset = 0.0
        self._invincible_remaining = Decimal("0.0")
        self._is_face_lost = False
        self._face_lost_duration = Decimal("0.0")
        self._is_game_over = False

    @property
    def life(self) -> int:
        return self._life

    @property
    def score(self) -> float:
        return float(self._score)

    @property
    def player(self) -> Rect:
        """プレイヤーの矩形のコピーを返す。"""
        return Rect(
            self._player.x,
            self._player.y,
            self._player.w,
            self._player.h,
        )

    @property
    def enemies(self) -> list[Rect]:
        """敵の矩形リストのコピーを返す。"""
        return self._enemies.copy()

    @property
    def scroll_offset(self) -> float:
        return self._scroll_offset

    @property
    def is_invincible(self) -> bool:
        return self._invincible_remaining > Decimal("0.0")

    @property
    def player_visible(self) -> bool:
        if not self.is_invincible:
            return True
        invincible_elapsed = (
            Decimal(str(INVINCIBLE_SECONDS)) - self._invincible_remaining
        )
        blink_period = Decimal(str(BLINK_PERIOD))
        phase = (invincible_elapsed + TIME_EPSILON) % blink_period
        return phase < blink_period / Decimal("2")

    @property
    def is_face_lost(self) -> bool:
        return self._is_face_lost

    @property
    def is_game_over(self) -> bool:
        return self._is_game_over

    def update(self, dt: float, face: FaceResult) -> None:
        """経過時間と顔検出結果に応じてゲーム状態を更新する。"""

        # ゲームオーバー後は状態を更新しない。
        if self._is_game_over:
            return

        if dt < 0:
            raise ValueError("経過時間に負の値は指定できません。")

        # dt自体は丸めず、Decimalに変換して累積する。
        elapsed_seconds = Decimal(str(dt))

        # 顔の検出状態を更新する。
        if face.detected:
            self._face_lost_duration = Decimal("0.0")
            self._is_face_lost = False
        else:
            self._face_lost_duration += elapsed_seconds

            # 累積時間が停止判定に達したかを確認する。
            if (
                self._face_lost_duration + TIME_EPSILON
                >= Decimal(str(FACE_LOST_SECONDS))
            ):
                self._is_face_lost = True

        # 顔を1秒以上検出できない場合はゲーム進行を停止する。
        if self._is_face_lost:
            return

        # 経過時間をスコアに加算する。
        self._score += elapsed_seconds

        # 顔を検出できている場合だけプレイヤーを移動する。
        if face.detected:
            dx, dy = face.direction
            move_distance = PLAYER_SPEED * FIELD_WIDTH * dt

            self._player.x += dx * move_distance
            self._player.y += dy * move_distance

            # プレイヤーがプレイ領域からはみ出さないようにする。
            self._player.x = max(
                0,
                min(self._player.x, FIELD_WIDTH - self._player.w),
            )
            self._player.y = max(
                0,
                min(self._player.y, FIELD_HEIGHT - self._player.h),
            )

        # 背景をスクロールさせる。
        self._scroll_offset = (
            self._scroll_offset
            + self._params.scroll_speed * FIELD_WIDTH * dt
        ) % FIELD_WIDTH

        # 手順7: 敵の出現時間を加算し、出現間隔に達するたびに敵を追加する。
        self._spawn_timer += elapsed_seconds

        spawn_interval = Decimal(str(self._params.spawn_interval))
        spawn_epsilon = min(TIME_EPSILON, spawn_interval * Decimal("1e-9"))

        while self._spawn_timer + spawn_epsilon >= spawn_interval:
            self._spawn_timer -= spawn_interval

            # Q-38: 上下にはみ出す範囲も含めて一様に出現させ、上下端の安全地帯をなくす。
            enemy_y = self._rng.uniform(
                -ENEMY_SIZE,
                FIELD_HEIGHT,
            )

            self._enemies.append(
                Rect(
                    FIELD_WIDTH,
                    enemy_y,
                    ENEMY_SIZE,
                    ENEMY_SIZE,
                )
            )

            # 浮動小数点誤差でわずかに不足していた場合は残余時間を0にしてループを終える。
            if self._spawn_timer < 0:
                self._spawn_timer = Decimal("0.0")
                break

        # 手順8: 新しく出現した敵も含めて左方向へ移動させ、画面左端から出た敵を削除する。
        enemy_move_distance = self._params.enemy_speed * FIELD_WIDTH * dt

        for enemy in self._enemies:
            enemy.x -= enemy_move_distance

        self._enemies = [
            enemy
            for enemy in self._enemies
            if enemy.x + enemy.w >= 0
        ]

        # 手順9: 無敵時間の残りを経過時間分だけ減らす。
        if self._invincible_remaining > Decimal("0.0"):
            self._invincible_remaining -= elapsed_seconds
            if self._invincible_remaining <= TIME_EPSILON:
                self._invincible_remaining = Decimal("0.0")

        # 手順10: 無敵でなければ衝突判定を行い、接触していればライフを1減らす。
        if not self.is_invincible and any(
            self._player.intersects(enemy) for enemy in self._enemies
        ):
            self._life -= 1
            self._invincible_remaining = Decimal(str(INVINCIBLE_SECONDS))

        # 手順11: ライフが0になったらゲームオーバーにする。
        if self._life <= 0:
            self._life = 0
            self._is_game_over = True


def format_score(score: float) -> str:
    """スコアを小数第1位まで切り捨てて文字列にする。"""
    if score < 0:
        raise ValueError("スコアに負の値は指定できません。")

    score_decimal = Decimal(str(score))

    # 境界付近の浮動小数点誤差だけを補正してから切り捨てる。
    truncated = (score_decimal + TIME_EPSILON).quantize(
        Decimal("0.1"),
        rounding=ROUND_DOWN,
    )
    return f"{truncated:.1f}"