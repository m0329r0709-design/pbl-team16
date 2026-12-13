import unittest
from unittest.mock import Mock, call, sentinel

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
        self.session.is_game_over = False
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
        self.flow.handle_key(Key.Q)
        self.assertIs(self.flow.screen, Screen.CONFIRM_EXIT)
        self.flow.handle_key(Key.LEFT)
        self.assertEqual(self.flow.menu_index, 0)
        self.flow.handle_key(Key.RIGHT)
        self.assertEqual(self.flow.menu_index, 1)

        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.PLAYING)
        self.assertIs(self.flow.session, self.session)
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

    def test_req_005_tick_enters_game_over_after_session_update(self):
        """REQ-005 (AC-005-1): after resuming from exit confirmation, the final
        update opens game over with Retry selected and stops further updates.
        """
        self._start_playing()
        self.flow.handle_key(Key.Q)
        self.flow.handle_key(Key.ENTER)

        def finish_game(dt, face):
            self.session.is_game_over = True

        self.session.update.side_effect = finish_game
        self.flow.tick(0.1, sentinel.face)

        self.assertIs(self.flow.screen, Screen.GAME_OVER)
        self.assertEqual(self.flow.menu_index, 0)
        self.assertIs(self.flow.session, self.session)
        self.flow.tick(0.2, sentinel.face)
        self.session.update.assert_called_once_with(0.1, sentinel.face)

    def test_req_005_game_over_navigation_stops_at_both_ends(self):
        """REQ-005 (AC-005-2): arrows select a game-over action without wrapping."""
        self._reach_game_over()
        steps = (
            (Key.LEFT, 0),
            (Key.RIGHT, 1),
            (Key.DOWN, 2),
            (Key.RIGHT, 2),
            (Key.UP, 1),
            (Key.LEFT, 0),
        )
        for key, expected in steps:
            with self.subTest(key=key, expected=expected):
                self.flow.handle_key(key)
                self.assertEqual(self.flow.menu_index, expected)
                self.assertIs(self.flow.screen, Screen.GAME_OVER)

        self.camera_ready.assert_called_once_with()
        self.session_factory.assert_called_once_with(self.params[Difficulty.NORMAL])

    def test_req_005_retry_starts_fresh_session_at_same_difficulty(self):
        """REQ-005 (AC-005-2): retry rechecks the camera and restarts the same difficulty."""
        self._reach_game_over()
        self.session_factory.side_effect = GameSession

        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.PLAYING)
        self.assertIs(self.flow.selected_difficulty, Difficulty.NORMAL)
        self.assertIsNot(self.flow.session, self.session)
        self.assertEqual(self.flow.session.life, 3)
        self.assertEqual(self.flow.session.score, 0.0)
        self.assertEqual(self.camera_ready.call_args_list, [call(), call()])
        expected_call = call(self.params[Difficulty.NORMAL])
        self.assertEqual(self.session_factory.call_args_list, [expected_call, expected_call])

    def test_req_003_camera_failure_prevents_retry(self):
        """REQ-003 (AC-003-7): retry without camera access opens the error screen."""
        self._reach_game_over()
        self.camera_ready.return_value = False

        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.CAMERA_ERROR)
        self.assertEqual(self.camera_ready.call_args_list, [call(), call()])
        self.session_factory.assert_called_once_with(self.params[Difficulty.NORMAL])

    def test_req_005_game_over_can_return_to_title(self):
        """REQ-005 (AC-005-2): the title action clears the finished game and difficulty."""
        self._reach_game_over()
        self.flow.handle_key(Key.DOWN)

        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.TITLE)
        self.assertIsNone(self.flow.session)
        self.assertIsNone(self.flow.selected_difficulty)
        self.camera_ready.assert_called_once_with()

    def test_req_005_game_over_can_exit_application(self):
        """REQ-005 (AC-005-2): the exit action selects the terminal screen."""
        self._reach_game_over()
        self.flow.handle_key(Key.DOWN)
        self.flow.handle_key(Key.DOWN)

        self.flow.handle_key(Key.ENTER)

        self.assertIs(self.flow.screen, Screen.EXITED)
        self.camera_ready.assert_called_once_with()

    def test_req_003_camera_loss_during_play_stops_updates(self):
        """REQ-003 (AC-003-7): camera loss immediately stops game updates."""
        self._start_playing()

        self.flow.on_camera_lost()
        self.flow.tick(0.1, sentinel.face)

        self.assertIs(self.flow.screen, Screen.CAMERA_ERROR)
        self.session.update.assert_not_called()

    def test_req_003_camera_loss_during_exit_confirmation_opens_error(self):
        """REQ-003 (AC-003-7): an error takes precedence over exit confirmation."""
        self._start_playing()
        self.flow.handle_key(Key.Q)
        self.assertIs(self.flow.screen, Screen.CONFIRM_EXIT)

        self.flow.on_camera_lost()
        self.flow.handle_key(Key.ENTER)
        self.flow.tick(0.1, sentinel.face)

        self.assertIs(self.flow.screen, Screen.CAMERA_ERROR)
        self.session.update.assert_not_called()

    def test_req_003_camera_loss_outside_active_game_leaves_screen_unchanged(self):
        """REQ-003 (AC-003-7): camera loss affects only play and exit confirmation."""
        self.flow.on_camera_lost()
        self.assertIs(self.flow.screen, Screen.TITLE)
        self._reach_game_over()

        self.flow.on_camera_lost()

        self.assertIs(self.flow.screen, Screen.GAME_OVER)

    def test_req_003_closing_camera_error_exits(self):
        """REQ-003 (AC-003-7): closing the camera error signals application exit."""
        self.camera_ready.return_value = False
        self._start_playing()
        self.assertIs(self.flow.screen, Screen.CAMERA_ERROR)

        self.flow.close_error()

        self.assertIs(self.flow.screen, Screen.EXITED)

    def test_req_003_close_error_outside_error_leaves_game_running(self):
        """REQ-003 (AC-003-7): only closing an active camera error exits."""
        self._start_playing()

        self.flow.close_error()
        self.flow.tick(0.1, sentinel.face)

        self.assertIs(self.flow.screen, Screen.PLAYING)
        self.session.update.assert_called_once_with(0.1, sentinel.face)

    def test_req_001_click_selects_difficulty_without_starting(self):
        """REQ-001 (AC-001-2): clicking a difficulty button only selects it."""
        for index, expected in enumerate(
            (Difficulty.EASY, Difficulty.NORMAL, Difficulty.HARD)
        ):
            with self.subTest(index=index):
                self.flow.handle_click(index)

                self.assertIs(self.flow.selected_difficulty, expected)
                self.assertIs(self.flow.screen, Screen.TITLE)

        self.camera_ready.assert_not_called()
        self.session_factory.assert_not_called()

    def test_req_002_enter_after_click_starts_with_clicked_difficulty(self):
        """REQ-002 (AC-002-1): the start button (Enter) starts the clicked difficulty."""
        self.flow.handle_click(2)

        self.flow.handle_key(Key.ENTER)

        self.session_factory.assert_called_once_with(self.params[Difficulty.HARD])
        self.assertIs(self.flow.screen, Screen.PLAYING)

    def test_req_001_click_out_of_range_on_title_is_ignored(self):
        """REQ-001 (AC-001-2): clicks outside the three difficulties change nothing."""
        self.flow.handle_click(1)

        for index in (-1, 3):
            with self.subTest(index=index):
                self.flow.handle_click(index)

                self.assertIs(self.flow.selected_difficulty, Difficulty.NORMAL)
                self.assertIs(self.flow.screen, Screen.TITLE)

    def test_req_007_click_yes_returns_to_title(self):
        """REQ-007 (AC-007-2): clicking Yes ends the game and returns to the title."""
        self._start_playing()
        self.flow.handle_key(Key.Q)

        self.flow.handle_click(0)

        self.assertIs(self.flow.screen, Screen.TITLE)
        self.assertIsNone(self.flow.session)
        self.assertIsNone(self.flow.selected_difficulty)

    def test_req_007_click_no_resumes_same_session(self):
        """REQ-007 (AC-007-3): clicking No closes the dialog and keeps the session."""
        self._start_playing()
        self.flow.handle_key(Key.Q)

        self.flow.handle_click(1)
        self.flow.tick(0.1, sentinel.face)

        self.assertIs(self.flow.screen, Screen.PLAYING)
        self.assertIs(self.flow.session, self.session)
        self.session.update.assert_called_once_with(0.1, sentinel.face)

    def test_req_005_click_retry_starts_fresh_session_at_same_difficulty(self):
        """REQ-005 (AC-005-2): clicking Retry restarts at the same difficulty."""
        self._reach_game_over()
        new_session = Mock(spec=GameSession)
        new_session.is_game_over = False
        self.session_factory.return_value = new_session

        self.flow.handle_click(0)

        self.assertIs(self.flow.screen, Screen.PLAYING)
        self.assertIs(self.flow.session, new_session)
        self.assertEqual(
            self.session_factory.call_args_list[-1],
            call(self.params[Difficulty.NORMAL]),
        )

    def test_req_003_click_retry_with_camera_failure_opens_error(self):
        """REQ-003 (AC-003-7), REQ-005 (AC-005-2): clicked Retry also checks the camera."""
        self._reach_game_over()
        self.camera_ready.return_value = False

        self.flow.handle_click(0)

        self.assertIs(self.flow.screen, Screen.CAMERA_ERROR)

    def test_req_005_click_title_returns_to_title(self):
        """REQ-005 (AC-005-2): clicking Back to title returns to the title screen."""
        self._reach_game_over()

        self.flow.handle_click(1)

        self.assertIs(self.flow.screen, Screen.TITLE)
        self.assertIsNone(self.flow.session)
        self.assertIsNone(self.flow.selected_difficulty)

    def test_req_005_click_exit_exits_application(self):
        """REQ-005 (AC-005-2): clicking Exit ends the application."""
        self._reach_game_over()

        self.flow.handle_click(2)

        self.assertIs(self.flow.screen, Screen.EXITED)

    def test_req_005_and_req_007_click_out_of_range_in_menus_is_ignored(self):
        """REQ-005 (AC-005-2), REQ-007 (AC-007-2/3): out-of-range clicks change nothing."""
        self._start_playing()
        self.flow.handle_key(Key.Q)
        for index in (-1, 2):
            with self.subTest(screen="confirm", index=index):
                self.flow.handle_click(index)

                self.assertIs(self.flow.screen, Screen.CONFIRM_EXIT)
                self.assertEqual(self.flow.menu_index, 1)

        self.flow.handle_key(Key.ENTER)
        self.session.is_game_over = True
        self.flow.tick(0.1, sentinel.face)
        for index in (-1, 3):
            with self.subTest(screen="game_over", index=index):
                self.flow.handle_click(index)

                self.assertIs(self.flow.screen, Screen.GAME_OVER)
                self.assertEqual(self.flow.menu_index, 0)

    def test_req_007_click_is_ignored_while_playing_and_after_error(self):
        """REQ-007, REQ-003 (AC-003-7): clicks do nothing in PLAYING, CAMERA_ERROR, EXITED."""
        self._start_playing()
        self.flow.handle_click(0)
        self.assertIs(self.flow.screen, Screen.PLAYING)
        self.assertIs(self.flow.session, self.session)

        self.flow.on_camera_lost()
        self.flow.handle_click(0)
        self.assertIs(self.flow.screen, Screen.CAMERA_ERROR)

        self.flow.close_error()
        self.flow.handle_click(0)
        self.assertIs(self.flow.screen, Screen.EXITED)

    def _reach_game_over(self):
        self.flow.handle_key(Key.RIGHT)
        self.flow.handle_key(Key.RIGHT)
        self.flow.handle_key(Key.ENTER)
        self.session.is_game_over = True
        self.flow.tick(0.1, sentinel.face)
        self.assertIs(self.flow.screen, Screen.GAME_OVER)

    def _start_playing(self):
        self.flow.handle_key(Key.RIGHT)
        self.flow.handle_key(Key.ENTER)
