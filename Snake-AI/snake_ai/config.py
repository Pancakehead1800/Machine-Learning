"""Shared defaults. Feature definitions live in features.py; network code in model.py."""
from pathlib import Path

MAX_MEMORY = 100_000
BATCH_SIZE = 512
LEARNING_RATE = 0.001
GAMMA = 0.9
HIDDEN_SIZE = 256
ACTION_COUNT = 3  # straight, right, left
CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "lookahead-loop-v1.pth"
