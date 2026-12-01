"""T-005 顔検出精度テスト（AC-003-2）。

対応REQ: REQ-003（AC-003-2） / 対応設計: DES-002・DES-003・DES-005、設計書7章
data/test_images/faces/ の顔画像20枚を FaceController.process に通し、返した枠が
answers.json に記録した顔中心を囲んでいる画像が16枚以上なら合格とする。
画像はリポジトリに入れない（Q-35）ため、画像がない環境では受入テストをスキップする。
判定に使う関数は、合成データと検出器の代替で常にテストする。
"""

import json
import os
import tempfile
import unittest

import numpy as np

import cv2

from facerunner.vision.face_control import FaceController, FaceDetector, FaceResult

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACES_DIR = os.path.join(REPO_ROOT, "data", "test_images", "faces")
ANSWERS_PATH = os.path.join(FACES_DIR, "answers.json")
# AC-003-2: 明るさ（明るい・暗い）× 距離（近い・遠い）の4条件 × 各5枚 = 20枚
REQUIRED_CONDITIONS = ("bright_near", "bright_far", "dark_near", "dark_far")
IMAGES_PER_CONDITION = 5
REQUIRED_IMAGES = len(REQUIRED_CONDITIONS) * IMAGES_PER_CONDITION
REQUIRED_SUCCESSES = 16  # AC-003-2: 16枚以上で合格


def load_answers(path):
    """answers.json を読み、{画像名: (x, y)} を返す。形式が違えば ValueError。REQ-003 AC-003-2"""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"answers.json が JSON として読めない: {e}") from e
    if not isinstance(data, dict) or not data:
        raise ValueError("answers.json は空でないオブジェクト {\"画像名\": [x, y]} にする")
    answers = {}
    for name, point in data.items():
        if (not isinstance(point, list) or len(point) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in point)):
            raise ValueError(f"{name} の正解は [x, y] の数値2つにする: {point!r}")
        answers[name] = (float(point[0]), float(point[1]))
    return answers


def box_contains(box, point):
    """枠 (x, y, w, h) が点 (px, py) を囲めば True（辺の上を含む）。None なら False。REQ-003 AC-003-2"""
    if box is None:
        return False
    x, y, w, h = box
    px, py = point
    return x <= px <= x + w and y <= py <= y + h


def missing_images(image_dir, answers):
    """answers に書かれた画像のうち、image_dir にないものの名前を返す。"""
    return sorted(name for name in answers if not os.path.isfile(os.path.join(image_dir, name)))


def evaluate(controller, image_dir, answers):
    """画像ごとに process し、選ばれた枠が正解の点を囲むかを {画像名: bool} で返す。REQ-003 AC-003-2

    画像として読めないファイルは ValueError。
    """
    results = {}
    for name, point in sorted(answers.items()):
        path = os.path.join(image_dir, name)
        # cv2.imread は Windows で日本語を含むパスを読めないため、バイト列から読み込む
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"画像として読めない: {path}")
        results[name] = box_contains(controller.process(frame).box, point)
    return results


def condition_of(name):
    """画像名から末尾の番号を除いた条件プレフィックスを返す（例: bright_near_01.png → bright_near）。"""
    stem = os.path.splitext(name)[0]
    head, _, tail = stem.rpartition("_")
    return head if head and tail.isdigit() else stem


def check_condition_breakdown(answers):
    """4条件（bright_near, bright_far, dark_near, dark_far）が各5枚かを確かめる。REQ-003 AC-003-2

    内訳が違えば、条件ごとの枚数を書いた ValueError を送出する。
    """
    counts = {}
    for name in answers:
        condition = condition_of(name)
        counts[condition] = counts.get(condition, 0) + 1
    expected = {condition: IMAGES_PER_CONDITION for condition in REQUIRED_CONDITIONS}
    if counts != expected:
        actual = ", ".join(f"{c}: {n}" for c, n in sorted(counts.items()))
        raise ValueError(
            f"画像は {', '.join(REQUIRED_CONDITIONS)} を各 {IMAGES_PER_CONDITION} 枚にする"
            f"（現在 {actual}）")


def run_acceptance(controller, image_dir, answers):
    """条件の内訳を確かめてから全画像を判定し、{画像名: bool} を返す。REQ-003 AC-003-2

    内訳が4条件 × 各5枚でなければ、検出する前に ValueError を送出する。
    """
    check_condition_breakdown(answers)
    return evaluate(controller, image_dir, answers)


def summarize_by_condition(results):
    """条件プレフィックスごとに (成功数, 枚数) を返す。"""
    summary = {}
    for name, ok in results.items():
        condition = condition_of(name)
        succeeded, total = summary.get(condition, (0, 0))
        summary[condition] = (succeeded + int(ok), total + 1)
    return summary


def format_report(results):
    """条件別の成功数と、失敗した画像名を文字列にする（T-007 の記録用）。"""
    lines = [f"  {condition}: {succeeded}/{total}"
             for condition, (succeeded, total) in sorted(summarize_by_condition(results).items())]
    failed = [name for name, ok in sorted(results.items()) if not ok]
    lines.append("  失敗: " + (", ".join(failed) if failed else "なし"))
    return "\n".join(lines)


def _images_ready():
    """answers.json があり、書かれた画像がすべてそろっていれば True。"""
    if not os.path.isfile(ANSWERS_PATH):
        return False
    try:
        answers = load_answers(ANSWERS_PATH)
    except ValueError:
        return True  # 形式の誤りはスキップせず、受入テストで失敗させる
    return not missing_images(FACES_DIR, answers)


def _skip_reason():
    """受入テストを飛ばす理由（スキップしたことと理由が結果に出る）。"""
    if not os.path.isfile(ANSWERS_PATH):
        return f"テスト画像がない（{ANSWERS_PATH} がない）"
    try:
        answers = load_answers(ANSWERS_PATH)
    except ValueError:
        return ""
    missing = missing_images(FACES_DIR, answers)
    return f"テスト画像がない（answers.json の {len(answers)} 枚のうち {len(missing)} 枚がない）"


class _FakeController:
    """FaceController の代替。画像ファイル名ごとに決めた FaceResult を返す。"""

    def __init__(self, results_by_shape):
        self._results = results_by_shape
        self.calls = 0

    def process(self, frame):
        self.calls += 1
        # 画像の幅を目印にして、どの画像かを見分ける
        return self._results[frame.shape[1]]


def _write_png(path, width, height=20):
    """幅 width の黒い PNG を書く。"""
    ok, buf = cv2.imencode(".png", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    buf.tofile(path)


class TestLoadAnswers(unittest.TestCase):
    """answers.json の読み込み（設計書7章の形式 {"name.png": [x, y]}）。"""

    def _write(self, tmp, content):
        path = os.path.join(tmp, "answers.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def test_req_003_ac_003_2_load_answers_valid(self):
        """REQ-003 AC-003-2: 画像名から顔中心 (x, y) への対応を読み込む。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, '{"bright_near_01.png": [320, 240], "dark_far_05.jpg": [10.5, 20]}')
            self.assertEqual(load_answers(path), {
                "bright_near_01.png": (320.0, 240.0),
                "dark_far_05.jpg": (10.5, 20.0),
            })

    def test_req_003_ac_003_2_load_answers_invalid(self):
        """REQ-003 AC-003-2: 形式が違う answers.json は ValueError。"""
        cases = {
            "not json": "{",
            "not object": "[1, 2]",
            "not pair": '{"a.png": [1]}',
            "not number": '{"a.png": ["1", 2]}',
            "bool": '{"a.png": [true, 2]}',
            "empty": "{}",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, content in cases.items():
                with self.subTest(case=name):
                    with self.assertRaises(ValueError):
                        load_answers(self._write(tmp, content))


class TestBoxContains(unittest.TestCase):
    """検出枠が顔中心を囲むかの判定（AC-003-2 の成功条件）。"""

    def test_req_003_ac_003_2_box_contains_inside_and_edges(self):
        """REQ-003 AC-003-2: 枠の内側と辺の上は囲んでいるとみなす。"""
        box = (10, 20, 30, 40)  # x: 10〜40, y: 20〜60
        for point in [(25, 40), (10, 20), (40, 60), (10, 60), (40, 20)]:
            with self.subTest(point=point):
                self.assertTrue(box_contains(box, point))

    def test_req_003_ac_003_2_box_contains_outside(self):
        """REQ-003 AC-003-2: 枠の外は囲んでいない。"""
        box = (10, 20, 30, 40)
        for point in [(9.9, 40), (40.1, 40), (25, 19.9), (25, 60.1)]:
            with self.subTest(point=point):
                self.assertFalse(box_contains(box, point))

    def test_req_003_ac_003_2_box_contains_none(self):
        """REQ-003 AC-003-2: 未検出（box が None）は失敗。"""
        self.assertFalse(box_contains(None, (0, 0)))


class TestEvaluate(unittest.TestCase):
    """画像ごとの成否の集計と、テスト画像がそろっているかの判定。"""

    def test_req_003_ac_003_2_evaluate_counts_per_image(self):
        """REQ-003 AC-003-2: 画像ごとに、選ばれた枠が正解の点を囲むかを判定する。"""
        with tempfile.TemporaryDirectory() as tmp:
            _write_png(os.path.join(tmp, "a.png"), width=30)
            _write_png(os.path.join(tmp, "b.png"), width=31)
            _write_png(os.path.join(tmp, "c.png"), width=32)
            controller = _FakeController({
                30: FaceResult(True, (0, 0, 10, 10), (0, 0)),   # (5, 5) を囲む → 成功
                31: FaceResult(True, (20, 0, 5, 5), (1, 0)),    # 囲まない → 失敗
                32: FaceResult(False, None, (0, 0)),            # 未検出 → 失敗
            })
            answers = {"a.png": (5, 5), "b.png": (5, 5), "c.png": (5, 5)}
            results = evaluate(controller, tmp, answers)
        self.assertEqual(results, {"a.png": True, "b.png": False, "c.png": False})
        self.assertEqual(controller.calls, 3)

    def test_req_003_ac_003_2_evaluate_unreadable_image_raises(self):
        """REQ-003 AC-003-2: 画像として読めないファイルは ValueError（テストデータの誤り）。"""
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "broken.png"), "w", encoding="utf-8") as f:
                f.write("not an image")
            with self.assertRaises(ValueError):
                evaluate(_FakeController({}), tmp, {"broken.png": (0, 0)})

    def test_req_003_ac_003_2_missing_images(self):
        """REQ-003 AC-003-2: answers.json に書かれた画像のうち、ないものを返す。"""
        with tempfile.TemporaryDirectory() as tmp:
            _write_png(os.path.join(tmp, "a.png"), width=10)
            answers = {"a.png": (0, 0), "b.png": (0, 0)}
            self.assertEqual(missing_images(tmp, answers), ["b.png"])

    def test_req_003_ac_003_2_summarize_by_condition(self):
        """REQ-003 AC-003-2: 画像名の条件（bright_near など）ごとに成功数を数える。"""
        results = {
            "bright_near_01.png": True, "bright_near_02.png": False,
            "dark_far_01.jpg": True, "other.png": True,
        }
        self.assertEqual(summarize_by_condition(results), {
            "bright_near": (1, 2), "dark_far": (1, 1), "other": (1, 1),
        })


class _AlwaysDetected:
    """どの画像でも画像全体を囲む枠を返す代替（検出はすべて成功する）。"""

    def __init__(self):
        self.calls = 0

    def process(self, frame):
        self.calls += 1
        return FaceResult(True, (0, 0, frame.shape[1], frame.shape[0]), (0, 0))


def _write_dataset(tmp, counts):
    """一時ディレクトリに {条件: 枚数} の合成画像と answers.json を作り、answers.json のパスを返す。"""
    answers = {}
    for condition, count in counts.items():
        for i in range(1, count + 1):
            name = f"{condition}_{i:02d}.png"
            _write_png(os.path.join(tmp, name), width=16, height=16)
            answers[name] = [8, 8]
    path = os.path.join(tmp, "answers.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(answers, f)
    return path


BALANCED = {"bright_near": 5, "bright_far": 5, "dark_near": 5, "dark_far": 5}


class TestConditionBreakdown(unittest.TestCase):
    """4条件 × 各5枚の内訳の確認（AC-003-2）。合成データは一時ディレクトリに作る。"""

    def test_req_003_ac_003_2_balanced_conditions_pass(self):
        """REQ-003 AC-003-2: 4条件が各5枚なら内訳の確認を通る。"""
        with tempfile.TemporaryDirectory() as tmp:
            answers = load_answers(_write_dataset(tmp, BALANCED))
            check_condition_breakdown(answers)  # 例外が出なければよい

    def test_req_003_ac_003_2_biased_conditions_rejected(self):
        """REQ-003 AC-003-2: 合計20枚でも条件が偏っていれば ValueError。"""
        cases = {
            "bright_near only": {"bright_near": 20},
            "6/4/5/5": {"bright_near": 6, "bright_far": 4, "dark_near": 5, "dark_far": 5},
            "unknown condition": {"bright_near": 5, "bright_far": 5, "dark_near": 5,
                                  "dark_far": 4, "dim_near": 1},
        }
        for name, counts in cases.items():
            with self.subTest(case=name):
                with tempfile.TemporaryDirectory() as tmp:
                    answers = load_answers(_write_dataset(tmp, counts))
                    self.assertEqual(len(answers), 20)
                    with self.assertRaises(ValueError):
                        check_condition_breakdown(answers)

    def test_req_003_ac_003_2_run_acceptance_balanced(self):
        """REQ-003 AC-003-2: 4条件が各5枚なら、全画像を判定した結果を返す。"""
        with tempfile.TemporaryDirectory() as tmp:
            answers = load_answers(_write_dataset(tmp, BALANCED))
            controller = _AlwaysDetected()
            results = run_acceptance(controller, tmp, answers)
        self.assertEqual(len(results), 20)
        self.assertEqual(sum(results.values()), 20)
        self.assertEqual(controller.calls, 20)

    def test_req_003_ac_003_2_run_acceptance_rejects_bias_before_detection(self):
        """REQ-003 AC-003-2: bright_near だけ20枚なら、全部検出できても合格にせず拒否する。"""
        with tempfile.TemporaryDirectory() as tmp:
            answers = load_answers(_write_dataset(tmp, {"bright_near": 20}))
            controller = _AlwaysDetected()
            with self.assertRaises(ValueError):
                run_acceptance(controller, tmp, answers)
        self.assertEqual(controller.calls, 0)


@unittest.skipUnless(_images_ready(), _skip_reason())
class TestFaceDetectionAccuracy(unittest.TestCase):
    """AC-003-2 の受入テスト（実画像と OpenCV 付属モデルを使う）。"""

    def test_req_003_ac_003_2_detects_16_of_20_faces(self):
        """REQ-003 AC-003-2: 4条件 × 各5枚の20枚中16枚以上で、操作に使う枠が顔中心を囲む。"""
        answers = load_answers(ANSWERS_PATH)
        try:
            results = run_acceptance(FaceController(FaceDetector()), FACES_DIR, answers)
        except ValueError as e:
            self.fail(f"テスト画像の内訳が AC-003-2 と違う: {e}")
        succeeded = sum(results.values())
        report = format_report(results)
        print(f"\nAC-003-2: {succeeded}/{len(results)} 枚で検出成功\n{report}")
        self.assertGreaterEqual(
            succeeded, REQUIRED_SUCCESSES,
            f"検出成功が {succeeded}/{len(results)} 枚（{REQUIRED_SUCCESSES} 枚以上が必要）\n{report}")


if __name__ == "__main__":
    unittest.main()
