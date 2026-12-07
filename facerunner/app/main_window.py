from __future__ import annotations

import logging
from time import perf_counter
from typing import TYPE_CHECKING

import cv2
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QKeyEvent, QPixmap
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QMainWindow, QStackedWidget, QVBoxLayout, QWidget

from facerunner.app.screen_flow import Key, Screen, ScreenFlow
from facerunner.game.config import Difficulty
from facerunner.game.session import CANVAS_HEIGHT, CANVAS_WIDTH, format_score
from facerunner.ui.renderer import render_field

if TYPE_CHECKING:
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
        self.loop_count = 0
        self.play_seconds = 0.0

        self.setWindowTitle("フェイスランナー")
        self.resize(CANVAS_WIDTH, CANVAS_HEIGHT)
        self._pages = QStackedWidget()
        self._pages.setStyleSheet(_MENU_STYLE)
        self.setCentralWidget(self._pages)

        self._title_page, title_layout = self._add_menu_page("titlePage")
        title_layout.addWidget(self._label("フェイスランナー", "titleHeading"))
        self._difficulty_choices = self._add_choices(
            title_layout, tuple(difficulty.label for difficulty in _DIFFICULTIES)
        )
        self._start_hint = self._label("スタート", "startHint")
        title_layout.addWidget(self._start_hint, alignment=Qt.AlignHCenter)
        title_layout.addWidget(self._label("矢印キーで難易度を選択、Enterで開始", "keyboardHint"))
        title_layout.addStretch()

        self._game_over_page, game_over_layout = self._add_menu_page("gameOverPage")
        game_over_layout.addWidget(self._label("GAME OVER", "gameOverHeading"))
        self._final_score = self._label("", "finalScore")
        game_over_layout.addWidget(self._final_score)
        self._game_over_choices = self._add_choices(
            game_over_layout, ("リトライ", "タイトルに戻る", "アプリ終了")
        )
        game_over_layout.addWidget(self._label("矢印キーで選択、Enterで決定", "keyboardHint"))
        game_over_layout.addStretch()

        self._play_page = self._label("", "playPage")
        self._pages.addWidget(self._play_page)
        self._refresh_screen()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_frame)
        self._timer.start(_FRAME_INTERVAL_MS)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = _QT_KEYS.get(event.key())
        if key is None:
            event.ignore()
            return

        previous_screen = self._flow.screen
        self._flow.handle_key(key)
        if self._flow.screen is not previous_screen:
            self._last_play_tick = None
        self._refresh_screen()
        event.accept()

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

        canvas = render_field(session, frame, face.box)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888)
        self._play_page.setPixmap(QPixmap.fromImage(image.copy()))

    def _refresh_screen(self) -> None:
        screen = self._flow.screen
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
            self._pages.setCurrentWidget(self._play_page)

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
