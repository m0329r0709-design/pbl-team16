import json
import tempfile
import unittest
from pathlib import Path

from facerunner.game.config import (
    ConfigError,
    Difficulty,
    DifficultyParams,
    load_difficulty,
)


class TestDifficulty(unittest.TestCase):
    """REQ-001: 難易度設定の読み込みテスト"""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.config_path = Path(self.temp_dir.name) / "difficulty.json"

    def write_config(self, data):
        self.config_path.write_text(
            json.dumps(data),
            encoding="utf-8",
        )
        return self.config_path

    def valid_data(self):
        return {
            "easy": {
                "scroll_speed": 0.14,
                "spawn_interval": 2.6,
                "enemy_speed": 0.21,
            },
            "normal": {
                "scroll_speed": 0.20,
                "spawn_interval": 2.0,
                "enemy_speed": 0.30,
            },
            "hard": {
                "scroll_speed": 0.26,
                "spawn_interval": 1.4,
                "enemy_speed": 0.39,
            },
        }

    def test_req_001_ac_001_3_load_all_difficulties(self):
        """REQ-001: 3種類の難易度設定を正しく読み込めること。"""
        path = self.write_config(self.valid_data())
        result = load_difficulty(path)

        self.assertEqual(
            set(result.keys()),
            {Difficulty.EASY, Difficulty.NORMAL, Difficulty.HARD},
        )

    def test_req_001_ac_001_3_difficulty_labels(self):
        """REQ-001: 各難易度の表示名が正しいこと。"""
        self.assertEqual(Difficulty.EASY.label, "かんたん")
        self.assertEqual(Difficulty.NORMAL.label, "ふつう")
        self.assertEqual(Difficulty.HARD.label, "むずかしい")

    def test_req_001_ac_001_3_parameter_values(self):
        """REQ-001: 各難易度の設定値が正しいこと。"""
        path = self.write_config(self.valid_data())
        result = load_difficulty(path)

        self.assertEqual(
            result[Difficulty.EASY],
            DifficultyParams(0.14, 2.6, 0.21),
        )
        self.assertEqual(
            result[Difficulty.NORMAL],
            DifficultyParams(0.20, 2.0, 0.30),
        )
        self.assertEqual(
            result[Difficulty.HARD],
            DifficultyParams(0.26, 1.4, 0.39),
        )

    def test_req_001_missing_file_raises_config_error(self):
        """REQ-001: ファイルが存在しない場合はConfigErrorになること。"""
        with self.assertRaises(ConfigError):
            load_difficulty(self.config_path)

    def test_req_001_invalid_json_raises_config_error(self):
        """REQ-001: JSON形式が不正な場合はConfigErrorになること。"""
        self.config_path.write_text("{invalid json", encoding="utf-8")

        with self.assertRaises(ConfigError):
            load_difficulty(self.config_path)

    def test_req_001_missing_difficulty_raises_config_error(self):
        """REQ-001: 難易度キーが不足している場合はConfigErrorになること。"""
        data = self.valid_data()
        del data["hard"]

        with self.assertRaises(ConfigError):
            load_difficulty(self.write_config(data))

    def test_req_001_missing_parameter_raises_config_error(self):
        """REQ-001: パラメータが不足している場合はConfigErrorになること。"""
        data = self.valid_data()
        del data["easy"]["enemy_speed"]

        with self.assertRaises(ConfigError):
            load_difficulty(self.write_config(data))

    def test_req_001_non_positive_value_raises_config_error(self):
        """REQ-001: 0以下の値はConfigErrorになること。"""
        for field in ("scroll_speed", "spawn_interval", "enemy_speed"):
            with self.subTest(field=field):
                data = self.valid_data()
                data["normal"][field] = 0

                with self.assertRaises(ConfigError):
                    load_difficulty(self.write_config(data))

    def test_req_001_invalid_utf8_raises_config_error(self):
        """REQ-001: UTF-8として読めないファイルはConfigErrorになること。"""
        self.config_path.write_bytes(b"\xff\xfe\xfa")

        with self.assertRaises(ConfigError):
            load_difficulty(self.config_path)

    def test_req_001_too_large_integer_raises_config_error(self):
        """REQ-001: floatで扱えない巨大な整数はConfigErrorになること。"""
        data = self.valid_data()
        data["easy"]["scroll_speed"] = 10**1000

        with self.assertRaises(ConfigError):
            load_difficulty(self.write_config(data))


if __name__ == "__main__":
    unittest.main()