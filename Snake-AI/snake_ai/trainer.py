"""Q-learning update, separate from the network architecture."""
import numpy as np
import torch
from torch import nn, optim


class QTrainer:
    def __init__(self, model, lr, gamma):
        self.model = model
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done):
        state = torch.as_tensor(np.asarray(state), dtype=torch.float32)
        next_state = torch.as_tensor(np.asarray(next_state), dtype=torch.float32)
        action = torch.as_tensor(np.asarray(action), dtype=torch.long)
        reward = torch.as_tensor(np.asarray(reward), dtype=torch.float32).reshape(-1)
        done = torch.as_tensor(done, dtype=torch.bool).reshape(-1)
        if state.ndim == 1:
            state, next_state, action = state[None], next_state[None], action[None]

        prediction = self.model(state)
        # Bootstrap values are fixed targets, not a second gradient path.
        with torch.no_grad():
            target = prediction.clone()
            q_next = self.model(next_state).max(dim=1).values
            target[torch.arange(len(done)), action.argmax(dim=1)] = (
                reward + self.gamma * q_next * (~done)
            )
        self.optimizer.zero_grad()
        loss = self.criterion(prediction, target)
        loss.backward()
        self.optimizer.step()
