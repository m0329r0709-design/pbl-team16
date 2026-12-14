from __future__ import annotations

import logging
from time import perf_counter
from typing import TYPE_CHECKING

import cv2
from PyQt5.QtCore import QPoint, QTimer, Qt
from PyQt5.QtGui import QCloseEvent, QImage, QKeyEvent, QKeySequence, QMouseEvent, QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QShortcut,
    QStackedLayout,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from facerunner.app.screen_flow import Key, Screen, ScreenFlow
from facerunner.game.config import Difficulty
from facerunner.game.session import CANVAS_HEIGHT, CANVAS_WIDTH, format_score
from facerunner.ui.renderer import (
    CAMERA_PREVIEW_HEIGHT,
    CAMERA_PREVIEW_WIDTH,
    render_camera_preview,
    render_field,
)

if TYPE_CHECKING:
    import numpy as np

    from facerunner.vision.camera import Camera
    from facerunner.vision.face_control import FaceController


_LOGGER = logging.getLogger(__name__)
_QT_KEYS = {
    Qt.Key_Up: Key.UP,
    Qt.Key_Down: Key.DOWN,
    Qt.Key_Left: Key.LEFT,
    Qt.Key_Right: Key.RIGHT,
    Qt.Key_Enter: Key.ENTER,
    Qt.Key_Return: Key.ENTER,
    Qt.Key_Q: Key.Q,
}
_DIFFICULTIES = (Difficulty.EASY, Difficulty.NORMAL, Difficulty.HARD)
_FRAME_INTERVAL_MS = 16
_MAX_FRAME_DT = 0.1
_CAMERA_PREVIEW_GAP = 16
_CAMERA_SCREENS = (Screen.PLAYING, Screen.CONFIRM_EXIT)
_MENU_STYLE = """
    QWidget#titlePage, QLabel#playPage { background-color: #1c2640; }
    QWidget#gameOverPage { background-color: #191919; }
    QLabel#titleHeading, QLabel#gameOverHeading {
        color: white; font-size: 44px; font-weight: bold;
    }
    QLabel#gameOverHeading { color: #ff5955; }
    QLabel#finalScore { color: white; font-size: 25px; font-weight: bold; }
    QLabel#menuChoice, QLabel#startHint {
        padding: 12px 18px; border: 2px solid #8d94a1; border-radius: 8px;
        background-color: #f5f6f8; color: #151b29; font-size: 19px;
        font-weight: bold; min-width: 115px;
    }
    QLabel#menuChoice[selected="true"] {
        background-color: #ffd65a; border-color: #e99b21;
    }
    QLabel#startHint { background-color: #25652e; border-color: #367d40; color: white; }
    QLabel#startHint:disabled {
        background-color: #303b52; border-color: #59667f; color: #bcc4d5;
    }
    QLabel#keyboardHint { color: #d0d7e3; font-size: 15px; }
    QWidget#playOverlay { background: transparent; }
    QLabel#faceLostWarning {
        color: white; background-color: rgba(130, 25, 30, 230);
        border: 2px solid white; border-radius: 8px;
        padding: 8px 14px; font-size: 19px; font-weight: bold;
    }
    QFrame#exitDialog {
        background-color: #26364e; border: 2px solid white;
        border-radius: 10px;
    }
    QLabel#exitQuestion { color: white; font-size: 21px; font-weight: bold; }
    QLabel#playHint {
        color: white; background-color: rgba(20, 30, 50, 220);
        padding: 5px 10px; font-size: 14px;
    }
"""


class MainWindow(QMainWindow):
    """DES-013: display menus and connect camera frames to the game loop."""

    def __init__(self, flow: ScreenFlow, camera: Camera, controller: FaceController) -> None:
        super().__init__()
        self._flow = flow
        self._camera = camera
        self._controller = controller
        self._last_play_tick: float | None = None
        self._frame_update_failed = False
        self._camera_error_dialog: QMessageBox | None = None
        self._closing = False
        self._play_time_checkpoint: float | None = None
        self.loop_count = 0
        self.play_seconds = 0.0

        self.setWindowTitle("フェイスランナー")
        self.resize(CANVAS_WIDTH, CANVAS_HEIGHT)
        self._pages = QStackedWidget()
        self._pages.setStyleSheet(_MENU_STYLE)
        self.setCentralWidget(self._pages)

        self._quit_shortcut = QShortcut(QKeySequence.Quit, self)
        self._quit_shortcut.activated.connect(self.close)

        self._title_page, title_layout = self._add_menu_page("titlePage")
        title_layout.addWidget(self._label("フェイスランナー", "titleHeading"))
        self._difficulty_choices = self._add_choices(
            title_layout, tuple(difficulty.label for difficulty in _DIFFICULTIES)
        )
        self._start_hint = self._label("スタート", "startHint")
        title_layout.addWidget(self._start_hint, alignment=Qt.AlignHCenter)
        title_layout.addWidget(self._label(
            "矢印キーと Enter、またはクリックで操作", "keyboardHint"
        ))
        title_layout.addStretch()

        self._game_over_page, game_over_layout = self._add_menu_page("gameOverPage")
        game_over_layout.addWidget(self._label("GAME OVER", "gameOverHeading"))
        self._final_score = self._label("", "finalScore")
        game_over_layout.addWidget(self._final_score)
        self._game_over_choices = self._add_choices(
            game_over_layout, ("リトライ", "タイトルに戻る", "アプリ終了")
        )
        game_over_layout.addWidget(self._label(
            "矢印キーと Enter、またはクリックで操作", "keyboardHint"
        ))
        game_over_layout.addStretch()

        # Keep the game preview alive behind warnings and the exit confirmation.
        self._play_container = QWidget()
        game_view = QWidget()
        game_view.setFixedSize(CANVAS_WIDTH, CANVAS_HEIGHT)
        play_stack = QStackedLayout(game_view)
        play_stack.setContentsMargins(0, 0, 0, 0)
        play_stack.setStackingMode(QStackedLayout.StackAll)
        self._play_page = self._label("", "playPage")
        play_stack.addWidget(self._play_page)

        self._camera_preview = self._label("", "cameraPreview")
        self._camera_preview.setFixedSize(CAMERA_PREVIEW_WIDTH, CAMERA_PREVIEW_HEIGHT)
        play_row = QHBoxLayout()
        play_row.setSpacing(0)
        play_row.addStretch()
        # Reserve the same space on the left to keep the game view centered.
        play_row.addSpacing(_CAMERA_PREVIEW_GAP + CAMERA_PREVIEW_WIDTH)
        play_row.addWidget(game_view)
        play_row.addSpacing(_CAMERA_PREVIEW_GAP)
        play_row.addWidget(self._camera_preview, alignment=Qt.AlignBottom)
        play_row.addStretch()
        play_layout = QVBoxLayout(self._play_container)
        play_layout.setContentsMargins(0, 0, 0, 0)
        play_layout.addStretch()
        play_layout.addLayout(play_row)
        play_layout.addStretch()

        self._play_overlay = QWidget()
        self._play_overlay.setObjectName("playOverlay")
        self._play_overlay.setAttribute(Qt.WA_TransparentForMouseEvents)
        overlay_layout = QVBoxLayout(self._play_overlay)
        overlay_layout.setContentsMargins(12, 12, 12, 12)
        self._face_lost_warning = self._label("顔が検出されていません", "faceLostWarning")
        self._face_lost_warning.setAttribute(Qt.WA_TransparentForMouseEvents)
        overlay_layout.addWidget(self._face_lost_warning, alignment=Qt.AlignHCenter)
        overlay_layout.addStretch()

        self._exit_dialog = QFrame()
        self._exit_dialog.setObjectName("exitDialog")
        dialog_layout = QVBoxLayout(self._exit_dialog)
        dialog_layout.setContentsMargins(24, 24, 24, 24)
        dialog_layout.setSpacing(16)
        dialog_layout.addWidget(
            self._label("ゲームを終了してタイトルに戻りますか？", "exitQuestion")
        )
        self._exit_choices = self._add_choices(dialog_layout, ("はい", "いいえ"))
        dialog_layout.addWidget(self._label(
            "矢印キーと Enter、またはクリックで操作", "keyboardHint"
        ))
        overlay_layout.addWidget(self._exit_dialog, alignment=Qt.AlignHCenter)
        overlay_layout.addStretch()
        play_hint = self._label("Qキーで終了", "playHint")
        play_hint.setAttribute(Qt.WA_TransparentForMouseEvents)
        overlay_layout.addWidget(play_hint, alignment=Qt.AlignLeft)

        play_stack.addWidget(self._play_overlay)
        play_stack.setCurrentWidget(self._play_overlay)
        self._pages.addWidget(self._play_container)
        self._face_lost_warning.hide()
        self._exit_dialog.hide()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_frame)
        self._timer.start(_FRAME_INTERVAL_MS)
        self._refresh_screen()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = _QT_KEYS.get(event.key())
        if key is None:
            event.ignore()
            return

        previous_screen = self._flow.screen
        self._flow.handle_key(key)
        self._refresh_after_input(previous_screen)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            event.ignore()
            return

        previous_screen = self._flow.screen
        point = event.pos()
        if previous_screen is Screen.TITLE and self._contains_click(self._start_hint, point):
            self._flow.handle_key(Key.ENTER)
        else:
            choices = {
                Screen.TITLE: self._difficulty_choices,
                Screen.GAME_OVER: self._game_over_choices,
                Screen.CONFIRM_EXIT: self._exit_choices,
            }.get(previous_screen, ())
            for index, choice in enumerate(choices):
                if self._contains_click(choice, point):
                    self._flow.handle_click(index)
                    break
            else:
                event.ignore()
                return

        self._refresh_after_input(previous_screen)
        event.accept()

    def _contains_click(self, widget: QWidget, point: QPoint) -> bool:
        return widget.isVisible() and widget.rect().contains(widget.mapFrom(self, point))

    def _refresh_after_input(self, previous_screen: Screen) -> None:
        if self._flow.screen is not previous_screen:
            self._last_play_tick = None
        self._refresh_screen()

    def _update_frame(self) -> None:
        try:
            self._process_frame()
        except Exception:
            # Keep the previous image and let the timer try again.
            if not self._frame_update_failed:
                _LOGGER.exception("Failed to update the game frame")
            self._frame_update_failed = True
        else:
            self._frame_update_failed = False

    def _process_frame(self) -> None:
        screen = self._flow.screen
        if screen not in _CAMERA_SCREENS:
            self._last_play_tick = None
            return

        dt = 0.0
        if screen is Screen.PLAYING:
            now = perf_counter()
            self.loop_count += 1
            self._record_play_time(now, playing=True)
            if self._last_play_tick is not None:
                dt = min(now - self._last_play_tick, _MAX_FRAME_DT)
            self._last_play_tick = now
        else:
            self._last_play_tick = None

        frame = self._camera.read()
        if frame is None:
            self._flow.on_camera_lost()
            self._refresh_screen()
            return

        face = self._controller.process(frame)
        self._flow.tick(dt, face)
        session = self._flow.session
        if self._flow.screen not in _CAMERA_SCREENS or session is None:
            self._refresh_screen()
            return

        canvas = render_field(session)
        preview = render_camera_preview(frame, face.box)
        self._play_page.setPixmap(self._to_pixmap(canvas))
        self._camera_preview.setPixmap(self._to_pixmap(preview))
        self._refresh_game_overlay()

    @staticmethod
    def _to_pixmap(canvas: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
        return QPixmap.fromImage(image.copy())

    def _refresh_game_overlay(self) -> None:
        """REQ-003 AC-003-3/8, REQ-007: reflect the active overlay state."""
        session = self._flow.session
        self._face_lost_warning.setVisible(
            bool(session is not None and session.is_face_lost)
        )
        confirm_exit = self._flow.screen is Screen.CONFIRM_EXIT
        self._play_overlay.setAttribute(Qt.WA_TransparentForMouseEvents, not confirm_exit)
        self._exit_dialog.setVisible(confirm_exit)
        if confirm_exit:
            self._highlight_choice(self._exit_choices, self._flow.menu_index)

    def _show_camera_error(self) -> None:
        """REQ-003 AC-003-7: show one error and exit after dismissal."""
        if self._camera_error_dialog is not None or self._closing:
            return
        self._timer.stop()
        dialog = QMessageBox(
            QMessageBox.Warning,
            "カメラエラー",
            "カメラ映像を取得できません。アプリを終了します。",
            QMessageBox.Ok,
            self,
        )
        dialog.setWindowModality(Qt.ApplicationModal)
        dialog.finished.connect(self._on_camera_error_closed)
        self._camera_error_dialog = dialog
        dialog.open()  # Non-blocking: do not nest the camera-frame event loop.

    def _on_camera_error_closed(self, _result: int) -> None:
        if self._closing:
            return
        self._camera_error_dialog = None
        self._flow.close_error()
        self._refresh_screen()

    def closeEvent(self, event: QCloseEvent) -> None:
        """REQ-003 AC-003-7: release the camera also on window close (X)."""
        if not self._closing:
            self._closing = True
            if self._play_time_checkpoint is not None:
                self._record_play_time(perf_counter(), playing=False)
            self._timer.stop()
            self._camera.release()
        super().closeEvent(event)

    def _record_play_time(self, now: float, *, playing: bool) -> None:
        """NFR-001: keep elapsed play time independent of the capped game dt."""
        if self._play_time_checkpoint is not None:
            self.play_seconds += now - self._play_time_checkpoint
        self._play_time_checkpoint = now if playing else None

    def _refresh_screen(self) -> None:
        screen = self._flow.screen
        playing = screen is Screen.PLAYING
        if playing != (self._play_time_checkpoint is not None):
            self._record_play_time(perf_counter(), playing=playing)
        if screen is Screen.TITLE:
            difficulty = self._flow.selected_difficulty
            selected_index = None if difficulty is None else _DIFFICULTIES.index(difficulty)
            self._highlight_choice(self._difficulty_choices, selected_index)
            self._start_hint.setEnabled(difficulty is not None)
            self._pages.setCurrentWidget(self._title_page)
        elif screen is Screen.GAME_OVER:
            session = self._flow.session
            if session is not None:
                self._final_score.setText(f"最終スコア  {format_score(session.score)} 秒")
            self._highlight_choice(self._game_over_choices, self._flow.menu_index)
            self._pages.setCurrentWidget(self._game_over_page)
        elif screen in _CAMERA_SCREENS:
            self._pages.setCurrentWidget(self._play_container)
            self._refresh_game_overlay()
        elif screen is Screen.CAMERA_ERROR:
            self._show_camera_error()
        elif screen is Screen.EXITED:
            self.close()

    def _add_menu_page(self, object_name: str) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        page.setObjectName(object_name)
        self._pages.addWidget(page)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(24)
        layout.addStretch()
        return page, layout

    def _add_choices(self, layout: QVBoxLayout, texts: tuple[str, ...]) -> tuple[QLabel, ...]:
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addStretch()
        choices = tuple(self._label(text, "menuChoice") for text in texts)
        for choice in choices:
            row.addWidget(choice)
        row.addStretch()
        layout.addLayout(row)
        return choices

    @staticmethod
    def _label(text: str, object_name: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName(object_name)
        label.setAlignment(Qt.AlignCenter)
        return label

    @staticmethod
    def _highlight_choice(choices: tuple[QLabel, ...], selected_index: int | None) -> None:
        for index, choice in enumerate(choices):
            selected = index == selected_index
            if choice.property("selected") != selected:
                choice.setProperty("selected", selected)
                style = choice.style()
                style.unpolish(choice)
                style.polish(choice)
                choice.update()
