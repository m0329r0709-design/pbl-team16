import random
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN

from .config import DifficultyParams


FIELD_WIDTH = 800
FIELD_HEIGHT = 450
HUD_HEIGHT = 40
CANVAS_WIDTH = 800
CANVAS_HEIGHT = 490
PLAYER_SIZE = 48
ENEMY_SIZE = 40
INITIAL_LIFE = 3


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
        self._score = 0.0
        self._player = Rect(
            80,
            (FIELD_HEIGHT - PLAYER_SIZE) / 2,
            PLAYER_SIZE,
            PLAYER_SIZE,
        )
        self._enemies: list[Rect] = []
        self._scroll_offset = 0.0
        self._is_invincible = False
        self._player_visible = True
        self._is_face_lost = False
        self._is_game_over = False

    @property
    def life(self) -> int:
        return self._life

    @property
    def score(self) -> float:
        return self._score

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
        return self._enemies.copy()

    @property
    def scroll_offset(self) -> float:
        return self._scroll_offset

    @property
    def is_invincible(self) -> bool:
        return self._is_invincible

    @property
    def player_visible(self) -> bool:
        return self._player_visible

    @property
    def is_face_lost(self) -> bool:
        return self._is_face_lost

    @property
    def is_game_over(self) -> bool:
        return self._is_game_over


def format_score(score: float) -> str:
    """スコアを小数第1位まで切り捨てて文字列にする。"""
    if score < 0:
        raise ValueError("スコアに負の値は指定できません。")

    truncated = Decimal(str(score)).quantize(
        Decimal("0.1"),
        rounding=ROUND_DOWN,
    )
    return f"{truncated:.1f}"