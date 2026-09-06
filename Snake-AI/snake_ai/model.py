"""Your model workspace: replace this baseline with your own configurable class.

TODO (yours): design how input size and hidden layer sizes build the network.
Contract: forward accepts (inputs,) or (batch, inputs) and returns 3 Q-values
per observation. Keep raw outputs (no softmax); these estimate action rewards.
The construction site is Agent.__init__ in agent.py.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .config import CHECKPOINT


class Linear_QNet(nn.Module):
    """Existing single-hidden-layer reference, deliberately left simple."""

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.linear3(F.relu(self.linear1(x)))

    def save(self, path=CHECKPOINT):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path=CHECKPOINT):
        path = Path(path)
        if not path.exists():
            return False
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return True
