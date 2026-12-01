"""T-002 顔の選択と方向判定（DES-003・DES-004）、T-004 検出結果を操作結果へ変換（DES-005）の単体テスト。

対応REQ: REQ-003（AC-003-1, AC-003-4, AC-003-6）
合成した検出枠（FaceBox）と検出器の代替だけを使い、カメラや実際の顔検出には依存しない。
"""

import dataclasses
import unittest

import numpy as np

from facerunner.vision.face_control import (
    FaceController,
    FaceResult,
    judge_direction,
    select_target,
)

# 映像サイズ 100×200。10% は x で 10px、y で 20px。
FRAME_SIZE = (100, 200)


def _box_centered_at(cx, cy, w=20, h=20):
    """中心が (cx, cy) になる枠 (x, y, w, h) を作る。"""
    return (int(cx - w / 2), int(cy - h / 2), w, h)


class TestFaceResult(unittest.TestCase):
    """FaceResult 型（設計書 3.3）を確かめる。"""

    def test_req_003_face_result_fields(self):
        """REQ-003: detected・box・direction を持ち、位置引数で作れる。"""
        result = FaceResult(True, (1, 2, 3, 4), (1, -1))
        self.assertTrue(result.detected)
        self.assertEqual(result.box, (1, 2, 3, 4))
        self.assertEqual(result.direction, (1, -1))

    def test_req_003_face_result_not_detected_equality(self):
        """REQ-003: 未検出の結果 FaceResult(False, None, (0, 0)) は値で比較できる。"""
        self.assertEqual(FaceResult(False, None, (0, 0)), FaceResult(False, None, (0, 0)))

    def test_req_003_face_result_is_frozen(self):
        """REQ-003: FaceResult は変更できない（frozen dataclass）。"""
        result = FaceResult(False, None, (0, 0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.detected = True


class TestSelectTarget(unittest.TestCase):
    """DES-003 select_target を確かめる。"""

    def test_req_003_ac_003_4_selects_largest_area(self):
        """REQ-003 AC-003-4: 面積（w×h）が最大の枠を返す。"""
        boxes = [(0, 0, 10, 10), (50, 50, 30, 20), (5, 5, 20, 20)]
        self.assertEqual(select_target(boxes), (50, 50, 30, 20))

    def test_req_003_ac_003_4_area_not_width(self):
        """REQ-003 AC-003-4: 幅や高さ単体ではなく面積で比べる。"""
        boxes = [(0, 0, 40, 5), (0, 0, 15, 15)]  # 200 と 225
        self.assertEqual(select_target(boxes), (0, 0, 15, 15))

    def test_req_003_ac_003_4_same_area_returns_first(self):
        """REQ-003 AC-003-4: 同じ面積の枠が複数あればリストの先頭側を返す。"""
        boxes = [(0, 0, 5, 5), (10, 0, 20, 10), (40, 0, 10, 20), (70, 0, 20, 10)]
        self.assertEqual(select_target(boxes), (10, 0, 20, 10))

    def test_req_003_ac_003_4_empty_returns_none(self):
        """REQ-003 AC-003-4: 空リストなら None。"""
        self.assertIsNone(select_target([]))

    def test_req_003_ac_003_4_input_not_modified(self):
        """REQ-003 AC-003-4: 入力のリストは変更しない。"""
        boxes = [(0, 0, 10, 10), (50, 50, 30, 20)]
        original = list(boxes)
        select_target(boxes)
        self.assertEqual(boxes, original)


class TestJudgeDirection(unittest.TestCase):
    """DES-004 judge_direction を確かめる（映像 100×200、中央 (50, 100)）。"""

    def test_req_003_ac_003_1_center_stays(self):
        """REQ-003 AC-003-1: 中央なら (0, 0)。"""
        self.assertEqual(judge_direction(_box_centered_at(50, 100), FRAME_SIZE), (0, 0))

    def test_req_003_ac_003_1_exactly_10_percent_stays(self):
        """REQ-003 AC-003-1: ずれがちょうど10%なら動かない（各方向）。"""
        cases = [(60, 100), (40, 100), (50, 120), (50, 80), (60, 120), (40, 80)]
        for cx, cy in cases:
            with self.subTest(center=(cx, cy)):
                self.assertEqual(
                    judge_direction(_box_centered_at(cx, cy), FRAME_SIZE), (0, 0))

    def test_req_003_ac_003_1_over_10_percent_moves(self):
        """REQ-003 AC-003-1: 10%を超えたら右+1・左-1・下+1・上-1。"""
        # 枠の幅・高さを奇数にして中心を 0.5px ずらし、10% をわずかに超えさせる。
        cases = [
            ((50, 90, 21, 20), (1, 0)),    # cx = 60.5 → 右
            ((29, 90, 21, 20), (-1, 0)),   # cx = 39.5 → 左
            ((40, 110, 20, 21), (0, 1)),   # cy = 120.5 → 下
            ((40, 69, 20, 21), (0, -1)),   # cy = 79.5 → 上
        ]
        for box, expected in cases:
            with self.subTest(box=box):
                self.assertEqual(judge_direction(box, FRAME_SIZE), expected)

    def test_req_003_ac_003_1_diagonal(self):
        """REQ-003 AC-003-1: 両軸とも10%を超えたら斜め (±1, ±1)。"""
        cases = [
            ((80, 170, 20, 20), (1, 1)),
            ((0, 170, 20, 20), (-1, 1)),
            ((80, 0, 20, 20), (1, -1)),
            ((0, 0, 20, 20), (-1, -1)),
        ]
        for box, expected in cases:
            with self.subTest(box=box):
                self.assertEqual(judge_direction(box, FRAME_SIZE), expected)

    def test_req_003_ac_003_1_one_axis_only(self):
        """REQ-003 AC-003-1: 片方の軸だけ10%を超えたら、その軸だけ動く。"""
        self.assertEqual(judge_direction(_box_centered_at(80, 120), FRAME_SIZE), (1, 0))
        self.assertEqual(judge_direction(_box_centered_at(60, 30), FRAME_SIZE), (0, -1))

    def test_req_003_ac_003_1_custom_dead_zone(self):
        """REQ-003 AC-003-1: dead_zone を変えると閾値も変わる。"""
        box = _box_centered_at(70, 100)  # ずれ 20px = 20%
        self.assertEqual(judge_direction(box, FRAME_SIZE), (1, 0))
        self.assertEqual(judge_direction(box, FRAME_SIZE, dead_zone=0.20), (0, 0))

    def test_req_003_ac_003_1_returns_int_tuple(self):
        """REQ-003 AC-003-1: 戻り値は int の (dx, dy) タプル。"""
        result = judge_direction(_box_centered_at(90, 190), FRAME_SIZE)
        self.assertIsInstance(result, tuple)
        self.assertTrue(all(type(v) is int for v in result))

    def test_req_003_ac_003_1_invalid_frame_size_raises(self):
        """REQ-003 AC-003-1: 幅・高さが0以下なら ValueError。"""
        box = (0, 0, 10, 10)
        for size in [(0, 200), (100, 0), (-1, 200), (100, -5)]:
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    judge_direction(box, size)



class _FakeDetector:
    """FaceDetector の代替。detect は決めた枠を返し、受け取った画像を記録する。"""

    def __init__(self, boxes=None, error=None):
        self._boxes = boxes if boxes is not None else []
        self._error = error
        self.frames = []

    def detect(self, frame):
        self.frames.append(frame)
        if self._error is not None:
            raise self._error
        return list(self._boxes)


def _frame(width=100, height=200):
    """BGR, uint8, (height, width, 3) の黒画像を作る。"""
    return np.zeros((height, width, 3), dtype=np.uint8)


class TestFaceControllerProcess(unittest.TestCase):
    """DES-005 FaceController.process を確かめる（映像 100×200、中央 (50, 100)）。"""

    def test_req_003_detected_returns_selected_box_and_direction(self):
        """REQ-003 AC-003-1/AC-003-4: 検出時は面積最大の枠とその方向を返す。"""
        small = (40, 90, 10, 10)        # 中央付近（選ばれなければ (0, 0)）
        large = (70, 150, 30, 40)       # 中心 (85, 170) → 右下
        detector = _FakeDetector([small, large])
        result = FaceController(detector).process(_frame())
        self.assertEqual(result, FaceResult(True, large, (1, 1)))

    def test_req_003_detected_center_returns_zero_direction(self):
        """REQ-003 AC-003-1: 検出されて中央にあれば detected=True・方向 (0, 0)。"""
        box = (40, 90, 20, 20)
        result = FaceController(_FakeDetector([box])).process(_frame())
        self.assertEqual(result, FaceResult(True, box, (0, 0)))

    def test_req_003_not_detected_returns_empty_result(self):
        """REQ-003 AC-003-6: 未検出なら FaceResult(False, None, (0, 0))。"""
        result = FaceController(_FakeDetector([])).process(_frame())
        self.assertEqual(result, FaceResult(False, None, (0, 0)))

    def test_req_003_frame_size_is_width_height(self):
        """REQ-003 AC-003-1: 方向判定には Frame の (幅, 高さ) を使う。"""
        # 幅 200・高さ 100 の映像。中心 (130, 50) は x だけ 10% を超える。
        box = (120, 40, 20, 20)
        result = FaceController(_FakeDetector([box])).process(_frame(width=200, height=100))
        self.assertEqual(result.direction, (1, 0))

    def test_req_003_passes_frame_to_detector(self):
        """REQ-003: 受け取った Frame をそのまま検出器に渡す。"""
        detector = _FakeDetector([])
        frame = _frame()
        FaceController(detector).process(frame)
        self.assertEqual(len(detector.frames), 1)
        self.assertIs(detector.frames[0], frame)

    def test_req_003_stateless_between_calls(self):
        """REQ-003 AC-003-6: 状態を持たず、前回の検出結果を引き継がない。"""
        detector = _FakeDetector([(70, 150, 30, 40)])
        controller = FaceController(detector)
        self.assertTrue(controller.process(_frame()).detected)
        detector._boxes = []
        self.assertEqual(controller.process(_frame()), FaceResult(False, None, (0, 0)))

    def test_req_003_detector_value_error_propagates(self):
        """REQ-003: 検出器の ValueError（形式の違う画像）はそのまま送出する。"""
        detector = _FakeDetector(error=ValueError("bad frame"))
        with self.assertRaises(ValueError):
            FaceController(detector).process(_frame())


if __name__ == "__main__":
    unittest.main()
