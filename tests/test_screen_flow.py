import unittest
from unittest.mock import Mock, sentinel

from facerunner.app.screen_flow import Key, Screen, ScreenFlow
from facerunner.game.config import Difficulty, DifficultyParams
from facerunner.game.session import GameSession


class TestScreenFlow(unittest.TestCase):
    def setUp(self):
        self.params = {
            Difficulty.EASY: DifficultyParams(0.14, 2.6, 0.21),
            Difficulty.NORMAL: DifficultyParams(0.20, 2.0, 0.30),
            Difficulty.HARD: DifficultyParams(0.26, 1.4, 0.39),
        }
        self.camera_ready = Mock(return_value=True)
        self.session = Mock(spec=GameSession)
        self.session.update = Mock()
        self.session_factory = Mock(return_value=self.session)
        self.flow = ScreenFlow(self.params, self.camera_ready, self.session_factory)

    def test_req_002_enter_without_selection_stays_on_title(self):
        """REQ-002 (AC-002-2): a difficulty must be selected before starting."""
        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.TITLE)
        self.assertIsNone(self.flow.selected_difficulty)
        self.assertIsNone(self.flow.session)
        self.camera_ready.assert_not_called()
        self.session_factory.assert_not_called()

    def test_req_001_first_arrow_selects_easy(self):
        """REQ-001 (AC-001-2): any first arrow selects easy on the title screen."""
        for key in (Key.UP, Key.DOWN, Key.LEFT, Key.RIGHT):
            with self.subTest(key=key):
                flow = ScreenFlow(self.params, self.camera_ready, self.session_factory)

                flow.handle_key(key)

                self.assertIs(flow.selected_difficulty, Difficulty.EASY)
                self.assertIs(flow.screen, Screen.TITLE)

        self.camera_ready.assert_not_called()
        self.session_factory.assert_not_called()

    def test_req_001_arrow_navigation_stops_at_both_ends(self):
        """REQ-001 (AC-001-2): arrows navigate the three choices without wrapping."""
        steps = (
            (Key.RIGHT, Difficulty.EASY),
            (Key.LEFT, Difficulty.EASY),
            (Key.UP, Difficulty.EASY),
            (Key.DOWN, Difficulty.NORMAL),
            (Key.RIGHT, Difficulty.HARD),
            (Key.DOWN, Difficulty.HARD),
            (Key.RIGHT, Difficulty.HARD),
            (Key.LEFT, Difficulty.NORMAL),
            (Key.UP, Difficulty.EASY),
        )
        for key, expected in steps:
            with self.subTest(key=key, expected=expected):
                self.flow.handle_key(key)
                self.assertIs(self.flow.selected_difficulty, expected)

        self.assertIs(self.flow.screen, Screen.TITLE)
        self.camera_ready.assert_not_called()
        self.session_factory.assert_not_called()

    def test_req_002_start_uses_selected_difficulty_parameters(self):
        """REQ-002 (AC-002-1), REQ-001 (AC-001-3): start with the selected settings."""
        self.flow.handle_key(Key.RIGHT)
        self.flow.handle_key(Key.RIGHT)
        self.flow.handle_key(Key.RIGHT)

        self.flow.handle_key(Key.ENTER)

        self.camera_ready.assert_called_once_with()
        self.session_factory.assert_called_once_with(self.params[Difficulty.HARD])
        self.assertIs(self.flow.session, self.session)
        self.assertIs(self.flow.screen, Screen.PLAYING)

    def test_req_003_camera_failure_prevents_start(self):
        """REQ-003 (AC-003-7): camera failure selects the error screen."""
        self.camera_ready.return_value = False
        self.flow.handle_key(Key.RIGHT)

        self.flow.handle_key(Key.ENTER)

        self.camera_ready.assert_called_once_with()
        self.session_factory.assert_not_called()
        self.assertIsNone(self.flow.session)
        self.assertIs(self.flow.screen, Screen.CAMERA_ERROR)

    def test_req_007_q_opens_exit_confirmation_with_no_selected(self):
        """REQ-007 (AC-007-1): Q opens confirmation with No selected."""
        self._start_playing()

        self.flow.handle_key(Key.Q)

        self.assertIs(self.flow.screen, Screen.CONFIRM_EXIT)
        self.assertEqual(self.flow.menu_index, 1)
        self.assertIs(self.flow.session, self.session)

    def test_req_007_and_req_010_tick_updates_only_while_playing(self):
        """REQ-007 (AC-007-1/3), REQ-010 (AC-010-3): skip updates until play resumes."""
        self.flow.tick(0.5, sentinel.face)
        self._start_playing()
        self.flow.tick(0.1, sentinel.face)
        self.session.update.assert_called_once_with(0.1, sentinel.face)
        self.session.update.reset_mock()

        self.flow.handle_key(Key.Q)
        self.flow.tick(2.0, sentinel.face)
        self.session.update.assert_not_called()

        self.flow.handle_key(Key.ENTER)
        self.session.update.assert_not_called()
        self.flow.tick(0.1, sentinel.face)
        self.session.update.assert_called_once_with(0.1, sentinel.face)

    def test_req_007_no_resumes_same_session(self):
        """REQ-007 (AC-007-3): No resumes the session with its existing state."""
        self._start_playing()
        self.session.is_face_lost = True
        self.flow.handle_key(Key.Q)
        self.assertIs(self.flow.screen, Screen.CONFIRM_EXIT)
        self.flow.handle_key(Key.LEFT)
        self.assertEqual(self.flow.menu_index, 0)
        self.flow.handle_key(Key.RIGHT)
        self.assertEqual(self.flow.menu_index, 1)

        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.PLAYING)
        self.assertIs(self.flow.session, self.session)
        self.assertTrue(self.flow.session.is_face_lost)
        self.assertIs(self.flow.selected_difficulty, Difficulty.EASY)
        self.camera_ready.assert_called_once_with()
        self.session_factory.assert_called_once_with(self.params[Difficulty.EASY])

    def test_req_007_yes_returns_to_title_and_clears_selection(self):
        """REQ-007 (AC-007-2): Yes ends the game and returns to an unselected title."""
        self._start_playing()
        self.flow.handle_key(Key.Q)
        self.flow.handle_key(Key.UP)
        self.assertEqual(self.flow.menu_index, 0)
        self.flow.handle_key(Key.DOWN)
        self.assertEqual(self.flow.menu_index, 1)
        self.flow.handle_key(Key.UP)

        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.TITLE)
        self.assertIsNone(self.flow.session)
        self.assertIsNone(self.flow.selected_difficulty)

    def _start_playing(self):
        self.flow.handle_key(Key.RIGHT)
        self.flow.handle_key(Key.ENTER)
