"""Small behavioral checks for the game/observation/training boundary."""
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pygame
import torch

from snake_ai.agent import Agent
from snake_ai.features import FEATURE_NAMES
from snake_ai.game import Direction, Point, SnakeGameAI
from snake_ai.model import Linear_QNet
from snake_ai.trainer import QTrainer


class BaselineTests(unittest.TestCase):
    def test_observation_reads_are_stable_and_reset_clears_history(self):
        game = SnakeGameAI(headless=True)
        agent = Agent()
        agent.reset_episode(game)
        history = list(agent.position_history)
        state = agent.get_state(game)
        np.testing.assert_array_equal(state, agent.get_state(game))
        self.assertEqual(list(agent.position_history), history)
        self.assertEqual(state.shape, (len(FEATURE_NAMES),))
        self.assertEqual(state[:10].tolist(), [0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
        game.food = Point(0, 0)
        game.play_step([1, 0, 0])
        agent.observe_move(game)
        self.assertTrue(game.past_states)
        snapshot = game.past_states[0][1]
        game.snake.append(Point(0, 20))
        self.assertNotEqual(tuple(game.snake), snapshot)
        game.reset()
        agent.reset_episode(game)
        self.assertFalse(game.past_states)
        self.assertEqual(list(agent.position_history), [game.head])

    def test_wall_collision_and_full_board_end_episode(self):
        game = SnakeGameAI(headless=True)
        game.head = Point(game.w - 20, 0)
        game.snake = [game.head, Point(game.w - 40, 0)]
        self.assertEqual(game.play_step([1, 0, 0])[:2], (-10, True))
        game = SnakeGameAI(w=120, h=60, headless=True)
        game.head = Point(20, 0)
        game.direction = Direction.LEFT
        game.food = Point(0, 0)
        game.snake = [game.head] + [Point(x, y) for y in range(0, 60, 20)
                                  for x in range(0, 120, 20)
                                  if Point(x, y) not in (game.head, game.food)]
        self.assertEqual(game.play_step([1, 0, 0]), (10, True, 1))
        self.assertIsNone(game.food)

    def test_single_and_batch_training_and_checkpoint_roundtrip(self):
        torch.manual_seed(7)
        model = Linear_QNet(len(FEATURE_NAMES), 16, 3)
        trainer = QTrainer(model, lr=0.001, gamma=0.9)
        state = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        before = model.linear1.weight.detach().clone()
        trainer.train_step(state, [1, 0, 0], 10, state, True)
        trainer.train_step([state, state], [[1, 0, 0], [0, 1, 0]], [10, -10],
                           [state, state], [False, True])
        self.assertFalse(torch.equal(before, model.linear1.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.pth"
            model.save(checkpoint)
            restored = Linear_QNet(len(FEATURE_NAMES), 16, 3)
            self.assertTrue(restored.load(checkpoint))
            torch.testing.assert_close(model(torch.from_numpy(state)), restored(torch.from_numpy(state)))

    def test_window_and_fast_toggle(self):
        game = SnakeGameAI()
        try:
            game.food = Point(0, 0)
            game._update_ui()
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
            game.play_step([1, 0, 0])
            self.assertFalse(game.render)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
            game.play_step([1, 0, 0])
            self.assertTrue(game.render)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            with self.assertRaises(SystemExit):
                game.play_step([1, 0, 0])
        finally:
            pygame.quit()


if __name__ == "__main__":
    unittest.main()
