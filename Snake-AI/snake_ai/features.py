"""One place to define observations. Keep FEATURE_NAMES and encode_state aligned."""
import numpy as np

from .game import BLOCK_SIZE, Direction, Point

FEATURE_NAMES = (
    "danger_straight", "danger_right", "danger_left",
    "danger_straight_2", "danger_right_2", "danger_left_2",
    "moving_left", "moving_right", "moving_up", "moving_down",
    "food_left", "food_right", "food_up", "food_down", "loop_detected",
)


def encode_state(game, position_history):
    """Return the original agent's 15 features without changing history on reads.

    The agent records each actual move separately. Replace or extend this function
    when experimenting with observations; input width comes from FEATURE_NAMES.
    """
    clockwise = (Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP)
    offsets = ((1, 0), (0, 1), (-1, 0), (0, -1))
    facing = clockwise.index(game.direction)
    danger = []
    for distance in (1, 2):
        for turn in (0, 1, -1):
            dx, dy = offsets[(facing + turn) % 4]
            point = Point(game.head.x + dx * BLOCK_SIZE * distance,
                          game.head.y + dy * BLOCK_SIZE * distance)
            danger.append(game.is_collision(point))
    food = game.food
    recent = list(position_history)[-4:]
    values = danger + [
        game.direction == direction
        for direction in (Direction.LEFT, Direction.RIGHT, Direction.UP, Direction.DOWN)
    ] + [
        food is not None and food.x < game.head.x,
        food is not None and food.x > game.head.x,
        food is not None and food.y < game.head.y,
        food is not None and food.y > game.head.y,
        len(recent) == 4 and game.head in recent[:-1],
    ]
    if len(values) != len(FEATURE_NAMES):
        raise ValueError("Update FEATURE_NAMES to match encode_state's output.")
    return np.asarray(values, dtype=np.float32)
