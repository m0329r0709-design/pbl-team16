import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class ConfigError(Exception):
    """難易度設定ファイルの読み込みエラー。"""


class Difficulty(Enum):
    EASY = "easy"
    NORMAL = "normal"
    HARD = "hard"

    @property
    def label(self) -> str:
        """難易度の日本語表示名を返す。"""
        labels = {
            Difficulty.EASY: "かんたん",
            Difficulty.NORMAL: "ふつう",
            Difficulty.HARD: "むずかしい",
        }
        return labels[self]


@dataclass(frozen=True)
class DifficultyParams:
    """難易度ごとのゲーム設定値。"""

    scroll_speed: float
    spawn_interval: float
    enemy_speed: float


def load_difficulty(
    path: str | Path = "config/difficulty.json",
) -> dict[Difficulty, DifficultyParams]:
    """難易度設定JSONを読み込む。"""

    try:
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigError(f"難易度設定を読み込めません: {error}") from error

    if not isinstance(data, dict):
        raise ConfigError("設定ファイルの形式が不正です。")

    result = {}

    required_fields = {
        "scroll_speed",
        "spawn_interval",
        "enemy_speed",
    }

    for difficulty in Difficulty:
        key = difficulty.value

        if key not in data:
            raise ConfigError(f"難易度設定が不足しています: {key}")

        params = data[key]

        if not isinstance(params, dict):
            raise ConfigError(f"{key} の設定形式が不正です。")

        if not required_fields.issubset(params.keys()):
            raise ConfigError(f"{key} のパラメータが不足しています。")

        values = [
            params["scroll_speed"],
            params["spawn_interval"],
            params["enemy_speed"],
        ]

        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(
                    f"{key} の設定値は正の数である必要があります。"
                )

            try:
                valid = math.isfinite(value) and value > 0
                float_value = float(value)
            except (OverflowError, ValueError):
                raise ConfigError(
                    f"{key} の設定値はfloatで扱える正の数である必要があります。"
                ) from None

            if not valid:
                raise ConfigError(
                    f"{key} の設定値は正の数である必要があります。"
                )

        result[difficulty] = DifficultyParams(
            scroll_speed=float(params["scroll_speed"]),
            spawn_interval=float(params["spawn_interval"]),
            enemy_speed=float(params["enemy_speed"]),
        )

    return result