from collections.abc import Callable
from enum import Enum, auto

from facerunner.game.config import Difficulty, DifficultyParams
from facerunner.game.session import GameSession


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
        if self.screen is not Screen.TITLE:
            return

        if key in _ARROW_STEPS:
            self._select_difficulty(_ARROW_STEPS[key])
            return

        difficulty = self.selected_difficulty
        if key is not Key.ENTER or difficulty is None:
            return

        if not self._camera_ready():
            self.screen = Screen.CAMERA_ERROR
            return

        self.session = self._session_factory(self._params[difficulty])
        self.screen = Screen.PLAYING

    def _select_difficulty(self, step: int) -> None:
        if self.selected_difficulty is None:
            self.selected_difficulty = Difficulty.EASY
            return

        index = _DIFFICULTIES.index(self.selected_difficulty)
        index = max(0, min(index + step, len(_DIFFICULTIES) - 1))
        self.selected_difficulty = _DIFFICULTIES[index]
