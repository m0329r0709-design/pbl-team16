"""T-001 カメラの取得・反転・解放（DES-001）の単体テスト。

対応REQ: REQ-002（AC-002-1）, REQ-003（AC-003-6, AC-003-7）, REQ-005（AC-005-2）
実カメラには依存せず、cv2.VideoCapture を代替オブジェクトに差し替えて確かめる。
"""

import unittest
from unittest import mock

import numpy as np

from facerunner.vision import camera as camera_module
from facerunner.vision.camera import Camera, flip_horizontal


def _make_capture(opened=True, read_result=(False, None)):
    """cv2.VideoCapture の代わりに使う代替オブジェクトを作る。"""
    cap = mock.MagicMock()
    cap.isOpened.return_value = opened
    cap.read.return_value = read_result
    return cap


def _synthetic_frame():
    """左右で値が異なる合成画像（BGR, uint8, (2, 3, 3)）を作る。"""
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    for x in range(3):
        frame[:, x, :] = (x * 10, x * 10 + 1, x * 10 + 2)
    return frame


class TestFlipHorizontal(unittest.TestCase):
    """左右反転（DES-001 read() の出力）を NumPy 配列で確かめる。"""

    def test_req_003_flip_horizontal_mirrors_columns(self):
        """REQ-003: 合成画像の左端と右端の列が入れ替わる。"""
        frame = _synthetic_frame()
        flipped = flip_horizontal(frame)
        np.testing.assert_array_equal(flipped, frame[:, ::-1, :])
        np.testing.assert_array_equal(flipped[:, 0, :], frame[:, 2, :])

    def test_req_003_flip_horizontal_keeps_shape_and_dtype(self):
        """REQ-003: 反転後も shape (h, w, 3) と dtype uint8 が変わらない。"""
        frame = _synthetic_frame()
        flipped = flip_horizontal(frame)
        self.assertEqual(flipped.shape, frame.shape)
        self.assertEqual(flipped.dtype, np.uint8)

    def test_req_003_flip_horizontal_does_not_modify_input(self):
        """REQ-003: 入力画像は変更しない。"""
        frame = _synthetic_frame()
        original = frame.copy()
        flip_horizontal(frame)
        np.testing.assert_array_equal(frame, original)


class TestCameraRead(unittest.TestCase):
    """read() の戻り値（DES-001）を確かめる。"""

    def test_req_003_ac_003_7_read_returns_none_when_not_opened(self):
        """REQ-003 AC-003-7: 開いていないとき read() は None。"""
        cam = Camera()
        self.assertFalse(cam.is_opened)
        self.assertIsNone(cam.read())

    def test_req_003_ac_003_7_read_returns_none_when_open_failed(self):
        """REQ-003 AC-003-7: open() に失敗したあと read() は None。"""
        cap = _make_capture(opened=False)
        with mock.patch.object(camera_module.cv2, "VideoCapture", return_value=cap):
            cam = Camera()
            self.assertFalse(cam.open())
            self.assertFalse(cam.is_opened)
            self.assertIsNone(cam.read())

    def test_req_003_ac_003_7_read_returns_none_when_grab_failed(self):
        """REQ-003 AC-003-7: 開いていても読み取りに失敗したら None。"""
        cap = _make_capture(opened=True, read_result=(False, None))
        with mock.patch.object(camera_module.cv2, "VideoCapture", return_value=cap):
            cam = Camera()
            self.assertTrue(cam.open())
            self.assertIsNone(cam.read())

    def test_req_003_ac_003_7_read_returns_none_when_frame_is_none(self):
        """REQ-003 AC-003-7: 成功フラグが True でも画像が None なら None。"""
        cap = _make_capture(opened=True, read_result=(True, None))
        with mock.patch.object(camera_module.cv2, "VideoCapture", return_value=cap):
            cam = Camera()
            cam.open()
            self.assertIsNone(cam.read())

    def test_req_003_ac_003_6_read_returns_flipped_frame(self):
        """REQ-003 AC-003-6: 読めたときは左右反転した Frame を返す。"""
        frame = _synthetic_frame()
        cap = _make_capture(opened=True, read_result=(True, frame.copy()))
        with mock.patch.object(camera_module.cv2, "VideoCapture", return_value=cap):
            cam = Camera()
            cam.open()
            result = cam.read()
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result, frame[:, ::-1, :])
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, frame.shape)


class TestCameraOpenRelease(unittest.TestCase):
    """open() / release() / is_opened（DES-001）を確かめる。"""

    def test_req_002_ac_002_1_open_uses_device_index(self):
        """REQ-002 AC-002-1: 指定したデバイス番号でカメラを開き、True を返す。"""
        cap = _make_capture(opened=True)
        with mock.patch.object(
            camera_module.cv2, "VideoCapture", return_value=cap
        ) as factory:
            cam = Camera(device_index=2)
            self.assertTrue(cam.open())
            self.assertTrue(cam.is_opened)
        self.assertEqual(factory.call_args.args[0], 2)

    def test_req_002_ac_002_1_open_twice_does_nothing(self):
        """REQ-002 AC-002-1: すでに開いていれば何もせず True を返す。"""
        cap = _make_capture(opened=True)
        with mock.patch.object(
            camera_module.cv2, "VideoCapture", return_value=cap
        ) as factory:
            cam = Camera()
            self.assertTrue(cam.open())
            self.assertTrue(cam.open())
        self.assertEqual(factory.call_count, 1)

    def test_req_003_ac_003_7_release_twice_does_not_raise(self):
        """REQ-003 AC-003-7: release() を2回呼んでもエラーにならない。"""
        cap = _make_capture(opened=True)
        with mock.patch.object(camera_module.cv2, "VideoCapture", return_value=cap):
            cam = Camera()
            cam.open()
            cam.release()
            cam.release()
        self.assertFalse(cam.is_opened)

    def test_req_003_ac_003_7_release_without_open_does_not_raise(self):
        """REQ-003 AC-003-7: 開いていなくても release() はエラーにならない。"""
        cam = Camera()
        cam.release()
        self.assertFalse(cam.is_opened)

    def test_req_003_ac_003_7_read_after_release_returns_none(self):
        """REQ-003 AC-003-7: 解放後の read() は None。"""
        frame = _synthetic_frame()
        cap = _make_capture(opened=True, read_result=(True, frame))
        with mock.patch.object(camera_module.cv2, "VideoCapture", return_value=cap):
            cam = Camera()
            cam.open()
            cam.release()
            self.assertIsNone(cam.read())

    def test_req_005_ac_005_2_reopen_after_release(self):
        """REQ-005 AC-005-2: 解放後にもう一度 open() できる（リトライ時）。"""
        with mock.patch.object(
            camera_module.cv2,
            "VideoCapture",
            side_effect=[_make_capture(opened=True), _make_capture(opened=True)],
        ) as factory:
            cam = Camera()
            cam.open()
            cam.release()
            self.assertTrue(cam.open())
            self.assertTrue(cam.is_opened)
        self.assertEqual(factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
