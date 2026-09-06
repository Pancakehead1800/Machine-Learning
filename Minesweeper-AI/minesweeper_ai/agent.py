"""Implement your policy here. No solver or learning algorithm is supplied."""

from collections.abc import Sequence

Cell = tuple[int, int]  # (x, y); index the board as board[y][x].
Board = Sequence[Sequence[int]]


class Agent:
    """A policy sees the visible board, never the environment's hidden mines."""

    def choose_action(self, board: Board, available_actions: Sequence[Cell]) -> Cell:
        """Return one legal reveal coordinate without modifying the inputs.

        Board values: -1 = covered, 0..8 = revealed clue, 10 = hit mine.
        Only call this during a live game with at least one available action.
        Keep inferred mines in your own knowledge; this game is reveal-only.
        Create a new Agent each episode if your implementation stores knowledge.
        Start with docs/AI_GUIDE.md, then replace this exception yourself.
        """
        raise NotImplementedError("Implement your move selection in Agent.choose_action.")
