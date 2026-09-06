"""One agent for memory and action selection, independent of feature count."""
import random
from collections import deque

import torch

from . import config
from .features import FEATURE_NAMES, encode_state
from .model import Linear_QNet
from .trainer import QTrainer


class Agent:
    def __init__(self, resume=False):
        self.n_games = 0
        self.memory = deque(maxlen=config.MAX_MEMORY)
        self.position_history = deque(maxlen=8)
        # Swap this one construction line when your model class is ready.
        self.model = Linear_QNet(len(FEATURE_NAMES), config.HIDDEN_SIZE, config.ACTION_COUNT)
        if resume and not self.model.load():
            raise FileNotFoundError(f"No checkpoint at {config.CHECKPOINT}")
        self.trainer = QTrainer(self.model, config.LEARNING_RATE, config.GAMMA)

    def reset_episode(self, game):
        self.position_history.clear()
        self.position_history.append(game.head)

    def observe_move(self, game):
        self.position_history.append(game.head)

    def get_state(self, game):
        return encode_state(game, self.position_history)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if not self.memory:
            return
        sample = random.sample(list(self.memory), min(len(self.memory), config.BATCH_SIZE))
        self.trainer.train_step(*zip(*sample))

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        epsilon = max(0, 80 - self.n_games)
        if random.randint(0, 200) < epsilon:
            move = random.randrange(config.ACTION_COUNT)
        else:
            with torch.no_grad():
                move = self.model(torch.as_tensor(state)).argmax().item()
        return [int(index == move) for index in range(config.ACTION_COUNT)]
