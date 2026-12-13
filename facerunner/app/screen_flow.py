from collections.abc import Callable
from enum import Enum, auto
from typing import TYPE_CHECKING

from facerunner.game.config import Difficulty, DifficultyParams
from facerunner.game.session import GameSession

if TYPE_CHECKING:
    from facerunner.vision.face_control import FaceResult


class Screen(Enum):
    TITLE = auto()
    PLAYING = auto()
    CONFIRM_EXIT = auto()
    GAME_OVER = auto()
    CAMERA_ERROR = auto()
    EXITED = auto()


class Key(Enum):
    UP = auto()
    DOWN = auto()
    LEFT = auto()
    RIGHT = auto()
    ENTER = auto()
    Q = auto()


_DIFFICULTIES = (Difficulty.EASY, Difficulty.NORMAL, Difficulty.HARD)
_ARROW_STEPS = {Key.UP: -1, Key.LEFT: -1, Key.DOWN: 1, Key.RIGHT: 1}
_CONFIRM_YES = 0
_CONFIRM_NO = 1
_GAME_OVER_RETRY = 0
_GAME_OVER_TITLE = 1
_GAME_OVER_EXIT = 2


class ScreenFlow:
    def __init__(
        self,
        params: dict[Difficulty, DifficultyParams],
        camera_ready: Callable[[], bool],
        session_factory: Callable[[DifficultyParams], GameSession] = GameSession,
    ) -> None:
        self._params = params
        self._camera_ready = camera_ready
        self._session_factory = session_factory
        self.screen = Screen.TITLE
        self.selected_difficulty: Difficulty | None = None
        self.menu_index = 0
        self.session: GameSession | None = None

    def handle_key(self, key: Key) -> None:
        if self.screen is Screen.PLAYING:
            if key is Key.Q:
                self.menu_index = _CONFIRM_NO
                self.screen = Screen.CONFIRM_EXIT
            return

        if self.screen is Screen.CONFIRM_EXIT:
            self._handle_exit_confirmation(key)
            return

        if self.screen is Screen.GAME_OVER:
            self._handle_game_over(key)
            return

        if self.screen is not Screen.TITLE:
            return

        if key in _ARROW_STEPS:
            self._select_difficulty(_ARROW_STEPS[key])
            return

        difficulty = self.selected_difficulty
        if key is not Key.ENTER or difficulty is None:
            return

        self._start_session(difficulty)

    def handle_click(self, index: int) -> None:
        """REQ-001 AC-001-2, REQ-005 AC-005-2, REQ-007 AC-007-2/3: clicked choice.

        TITLE では難易度を選ぶだけで開始しない（開始ボタンは Enter として渡される）。
        終了確認・ゲームオーバーでは、その選択肢で Enter と同じ決定をする。
        範囲外の番号と、それ以外の画面では何もしない。
        """
        if self.screen is Screen.TITLE:
            if 0 <= index < len(_DIFFICULTIES):
                self.selected_difficulty = _DIFFICULTIES[index]
            return

        if self.screen is Screen.CONFIRM_EXIT:
            last = _CONFIRM_NO
        elif self.screen is Screen.GAME_OVER:
            last = _GAME_OVER_EXIT
        else:
            return

        if not 0 <= index <= last:
            return
        self.menu_index = index
        self.handle_key(Key.ENTER)

    def tick(self, dt: float, face: "FaceResult") -> None:
        session = self.session
        if self.screen is not Screen.PLAYING or session is None:
            return

        session.update(dt, face)
        if session.is_game_over:
            self.menu_index = _GAME_OVER_RETRY
            self.screen = Screen.GAME_OVER

    def on_camera_lost(self) -> None:
        if self.screen in (Screen.PLAYING, Screen.CONFIRM_EXIT):
            self.screen = Screen.CAMERA_ERROR

    def close_error(self) -> None:
        if self.screen is Screen.CAMERA_ERROR:
            self.screen = Screen.EXITED

    def _start_session(self, difficulty: Difficulty) -> None:
        if not self._camera_ready():
            self.screen = Screen.CAMERA_ERROR
            return

        self.session = self._session_factory(self._params[difficulty])
        self.screen = Screen.PLAYING

    def _handle_exit_confirmation(self, key: Key) -> None:
        if key in _ARROW_STEPS:
            index = self.menu_index + _ARROW_STEPS[key]
            self.menu_index = max(_CONFIRM_YES, min(index, _CONFIRM_NO))
            return

        if key is not Key.ENTER:
            return

        if self.menu_index == _CONFIRM_YES:
            self._return_to_title()
        else:
            self.screen = Screen.PLAYING

    def _handle_game_over(self, key: Key) -> None:
        if key in _ARROW_STEPS:
            index = self.menu_index + _ARROW_STEPS[key]
            self.menu_index = max(_GAME_OVER_RETRY, min(index, _GAME_OVER_EXIT))
            return

        if key is not Key.ENTER:
            return

        if self.menu_index == _GAME_OVER_RETRY:
            difficulty = self.selected_difficulty
            if difficulty is not None:
                self._start_session(difficulty)
        elif self.menu_index == _GAME_OVER_TITLE:
            self._return_to_title()
        elif self.menu_index == _GAME_OVER_EXIT:
            self.screen = Screen.EXITED

    def _return_to_title(self) -> None:
        self.session = None
        self.selected_difficulty = None
        self.screen = Screen.TITLE

    def _select_difficulty(self, step: int) -> None:
        if self.selected_difficulty is None:
            self.selected_difficulty = Difficulty.EASY
            return

        index = _DIFFICULTIES.index(self.selected_difficulty)
        index = max(0, min(index + step, len(_DIFFICULTIES) - 1))
        self.selected_difficulty = _DIFFICULTIES[index]
