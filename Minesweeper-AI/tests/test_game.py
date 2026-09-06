"""Contract checks for the retained game; no AI implementation tests yet."""

import os
import random
import unittest

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import pygame

from minesweeper_ai.agent import Agent
from minesweeper_ai.game import MinesweeperAI


class GameContractTests(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        self.game = MinesweeperAI(w=11, h=7)
        self.game.render = False

    def tearDown(self):
        pygame.quit()

    def test_safe_opening_clues_and_observation_on_rectangular_board(self):
        game = self.game
        observation, reward, status = game.step((5, 3))
        self.assertEqual(len(game.mines), 10)
        self.assertTrue(all(abs(x - 5) > 1 or abs(y - 3) > 1 for x, y in game.mines))
        self.assertEqual(game.board[3][5], 0)
        self.assertEqual(observation.shape, (2, 7, 11))
        self.assertIn(status, (0, 1))
        self.assertEqual(reward, 1.0 if status == 1 else 0.05)
        revealed = 0
        for y, row in enumerate(game.board):
            for x, value in enumerate(row):
                if value >= 0:
                    revealed += 1
                    expected = sum((x + dx, y + dy) in game.mines
                                   for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                                   if (dx, dy) != (0, 0))
                    self.assertEqual(value, expected)
                    self.assertAlmostEqual(float(observation[0, y, x]), value / 8)
                self.assertEqual(observation[1, y, x], float(value == -1))
        self.assertEqual(game.hidden_space, 77 - 10 - revealed)

    def test_loss_and_reset(self):
        game = self.game
        game.play_step((0, 0))
        # Ground truth is used only to test the environment's loss transition.
        mine = next(iter(game.mines))
        _, reward, status = game.step(mine)
        self.assertEqual((reward, status), (-1.0, -1))
        self.assertEqual(game.board[mine[1]][mine[0]], 10)
        with self.assertRaises(ValueError):
            game.play_step(game.available_actions()[0])
        game.reset()
        self.assertEqual((game.clicks, game.hidden_space, game.status), (0, 67, 0))
        self.assertFalse(game.mines)
        self.assertEqual(len(game.available_actions()), 77)

    def test_win_after_all_safe_cells_are_revealed(self):
        game = self.game
        status = game.play_step((0, 0))
        for point in game.available_actions():
            x, y = point
            if point not in game.mines and game.board[y][x] == -1:
                _, reward, status = game.step(point)
        self.assertEqual(status, 1)
        self.assertEqual(game.hidden_space, 0)
        self.assertEqual(game.status, 1)

    def test_invalid_actions_do_not_change_state(self):
        game = self.game
        for point in ((-1, 0), (11, 0), (0, 7)):
            with self.assertRaises(ValueError):
                game.play_step(point)
        self.assertEqual(game.clicks, 0)
        self.assertFalse(game.mines)
        game.play_step((0, 0))
        before = (game.clicks, game.hidden_space)
        with self.assertRaises(ValueError):
            game.play_step((0, 0))
        self.assertEqual((game.clicks, game.hidden_space), before)

    def test_impossible_boards_fail_instead_of_hanging(self):
        for dimensions in ((0, 9), (3, 3), (4, 4), (-1, 9)):
            with self.assertRaises(ValueError):
                MinesweeperAI(*dimensions)

    def test_agent_remains_unimplemented(self):
        with self.assertRaises(NotImplementedError):
            Agent().choose_action(((-1,),), ((0, 0),))


if __name__ == "__main__":
    unittest.main()
