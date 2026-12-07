"""T-003 Haar Cascade による顔検出（DES-002）の単体テスト。

対応REQ: REQ-003（AC-003-2）, NFR-001
顔が写った画像での検出精度は T-005（AC-003-2）で確かめる。ここでは、
OpenCV 付属モデルの読み込み・顔なし画像・戻り値の形式・例外を確かめる。
検出ありの場合は cv2.CascadeClassifier を代替オブジェクトに差し替えて確かめる。
"""

import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from facerunner.vision import face_control
from facerunner.vision.face_control import FaceDetector, FaceDetectorError


def _bgr(h=120, w=160, value=128):
    """一様な色の BGR 画像（uint8, (h, w, 3)）を作る。"""
    return np.full((h, w, 3), value, dtype=np.uint8)


def _fake_classifier(detections):
    """detectMultiScale が detections を返す代替の分類器を作る。"""
    fake = mock.MagicMock()
    fake.empty.return_value = False
    fake.detectMultiScale.return_value = detections
    return fake


class TestFaceDetectorModel(unittest.TestCase):
    """コンストラクタでのモデル読み込み（DES-002）。"""

    def test_req_003_default_cascade_loads(self):
        """REQ-003: cascade_path=None なら OpenCV 付属のモデルを読み込める。"""
        FaceDetector()  # 例外が出なければよい

    def test_req_003_missing_model_raises(self):
        """REQ-003: 存在しないモデルファイルなら FaceDetectorError。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "missing.xml")
            with self.assertRaises(FaceDetectorError):
                FaceDetector(cascade_path=path)

    def test_req_003_broken_model_raises(self):
        """REQ-003: モデルとして読めないファイルなら FaceDetectorError。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "broken.xml")
            with open(path, "w", encoding="utf-8") as f:
                f.write("this is not a cascade")
            with self.assertRaises(FaceDetectorError):
                FaceDetector(cascade_path=path)

    def test_req_003_default_model_path_unavailable_raises(self):
        """REQ-003: cv2.data や haarcascades がなく既定パスを作れないときも FaceDetectorError。"""
        # cv2.data はあるが haarcascades がない環境
        with mock.patch.object(face_control.cv2, "data", types.SimpleNamespace()):
            with self.assertRaises(FaceDetectorError):
                FaceDetector()
        # cv2 に data がない環境（cv2 を data を持たない代替に差し替える）
        cv2_without_data = types.SimpleNamespace(
            CascadeClassifier=face_control.cv2.CascadeClassifier,
            error=face_control.cv2.error,
        )
        with mock.patch.object(face_control, "cv2", cv2_without_data):
            with self.assertRaises(FaceDetectorError):
                FaceDetector()

    def test_req_003_error_is_exception(self):
        """REQ-003: FaceDetectorError は Exception の派生クラス（main で捕まえられる）。"""
        self.assertTrue(issubclass(FaceDetectorError, Exception))


class TestFaceDetectorDetect(unittest.TestCase):
    """detect の戻り値（DES-002）。"""

    def test_req_003_no_face_returns_empty_list(self):
        """REQ-003: 顔のない画像では空リストを返す。"""
        detector = FaceDetector()
        for value in (0, 128, 255):
            with self.subTest(value=value):
                self.assertEqual(detector.detect(_bgr(value=value)), [])

    def test_req_003_returns_list_of_int_tuples(self):
        """REQ-003: 検出枠を (x, y, w, h) の int タプルのリストで返す。"""
        detections = np.array([[10, 20, 30, 40], [50, 10, 40, 40]], dtype=np.int32)
        with mock.patch.object(face_control.cv2, "CascadeClassifier",
                               return_value=_fake_classifier(detections)):
            detector = FaceDetector()
            boxes = detector.detect(_bgr())
        self.assertIsInstance(boxes, list)
        self.assertEqual(sorted(boxes), [(10, 20, 30, 40), (50, 10, 40, 40)])
        for box in boxes:
            self.assertIsInstance(box, tuple)
            self.assertTrue(all(type(v) is int for v in box))

    def test_req_003_passes_grayscale_and_parameters(self):
        """REQ-003 / NFR-001: グレースケール画像と指定した検出パラメータで検出する。"""
        fake = _fake_classifier(())
        with mock.patch.object(face_control.cv2, "CascadeClassifier", return_value=fake):
            detector = FaceDetector(scale_factor=1.2, min_neighbors=3, min_size=(40, 50))
            detector.detect(_bgr(h=120, w=160))
        args, kwargs = fake.detectMultiScale.call_args
        gray = args[0]
        self.assertEqual(gray.shape, (120, 160))
        self.assertEqual(gray.dtype, np.uint8)
        self.assertEqual(kwargs["scaleFactor"], 1.2)
        self.assertEqual(kwargs["minNeighbors"], 3)
        self.assertEqual(tuple(kwargs["minSize"]), (40, 50))

    def test_req_003_ac_003_2_default_parameters(self):
        """REQ-003 AC-003-2 / NFR-001: 既定の検出パラメータは T-007 で決めた値（設計書 DES-002）。"""
        fake = _fake_classifier(())
        with mock.patch.object(face_control.cv2, "CascadeClassifier", return_value=fake):
            FaceDetector().detect(_bgr())
        _, kwargs = fake.detectMultiScale.call_args
        self.assertEqual(kwargs["scaleFactor"], 1.1)
        self.assertEqual(kwargs["minNeighbors"], 3)
        self.assertEqual(tuple(kwargs["minSize"]), (60, 60))

    def test_req_003_ac_003_2_applies_clahe_before_detection(self):
        """REQ-003 AC-003-2: グレースケール化した画像に CLAHE をかけてから検出する（暗い画像対策）。"""
        rng = np.random.default_rng(0)
        # 暗くコントラストの低い画像（画素値 0〜15）
        frame = rng.integers(0, 16, size=(120, 160, 3), dtype=np.uint8)
        fake = _fake_classifier(())
        with mock.patch.object(face_control.cv2, "CascadeClassifier", return_value=fake):
            FaceDetector().detect(frame)
        args, _ = fake.detectMultiScale.call_args
        gray = face_control.cv2.cvtColor(frame, face_control.cv2.COLOR_BGR2GRAY)
        expected = face_control.cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        np.testing.assert_array_equal(args[0], expected)
        self.assertGreater(int(args[0].max()) - int(args[0].min()),
                           int(gray.max()) - int(gray.min()))

    def test_req_003_boxes_inside_image(self):
        """REQ-003: はみ出した枠は画像内に収めて返し、面積0になる枠は返さない。"""
        detections = np.array([
            [-5, -10, 30, 40],    # 左上にはみ出す → (0, 0, 25, 30)
            [150, 100, 20, 30],   # 右下にはみ出す → (150, 100, 10, 20)
            [170, 10, 20, 20],    # 完全に外 → 除外
        ], dtype=np.int32)
        with mock.patch.object(face_control.cv2, "CascadeClassifier",
                               return_value=_fake_classifier(detections)):
            boxes = FaceDetector().detect(_bgr(h=120, w=160))
        self.assertEqual(sorted(boxes), [(0, 0, 25, 30), (150, 100, 10, 20)])

    def test_req_003_input_frame_not_modified(self):
        """REQ-003: 入力画像は変更しない。"""
        frame = _bgr()
        frame[10:20, 10:20] = (0, 0, 255)
        original = frame.copy()
        FaceDetector().detect(frame)
        np.testing.assert_array_equal(frame, original)


class TestFaceDetectorInvalidFrame(unittest.TestCase):
    """detect の入力形式エラー（DES-002, 設計書6章）。"""

    def test_req_003_invalid_frame_raises_value_error(self):
        """REQ-003: 3チャンネル uint8 以外の画像なら ValueError。"""
        detector = FaceDetector()
        cases = {
            "grayscale": np.zeros((120, 160), dtype=np.uint8),
            "4 channels": np.zeros((120, 160, 4), dtype=np.uint8),
            "float": np.zeros((120, 160, 3), dtype=np.float32),
            "empty": np.zeros((0, 0, 3), dtype=np.uint8),
            "not ndarray": [[[0, 0, 0]]],
            "None": None,
        }
        for name, frame in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    detector.detect(frame)


if __name__ == "__main__":
    unittest.main()
