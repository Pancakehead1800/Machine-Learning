# Minesweeper AI workspace

A human-playable Pygame board and a clean place to implement your own solver.
**No active AI is implemented yet.** The old experiments are preserved in
`archive/legacy/`, with their problems documented in `archive/README.md`.

## Run

From this directory, with Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```powershell
uv sync
uv run python -m minesweeper_ai
```

Only NumPy and Pygame are needed. If you later choose neural networks, install
the optional dependencies with `uv sync --extra learning`. Nothing trains or
loads a checkpoint automatically.

Click a covered tile to reveal it. Arrow keys move the outlined selection;
Enter or Space reveals it. R starts a new board; Escape exits. A win or loss
stays visible until reset. The game is reveal-only; there are no flag actions.

![ALGORY game preview](docs/game-preview.png)

## Where to work

```text
minesweeper_ai/
    __init__.py       Package marker; no startup side effects
    __main__.py       Human-play entry point
    game.py           Existing game2 environment + ALGORY presentation
    agent.py          Your move-selection method (currently unimplemented)
docs/
    AI_GUIDE.md       Algorithm explanations, tradeoffs, and milestones
tests/
    test_game.py      Game contract checks using an offscreen display
archive/
    README.md         Inventory and known issues
    legacy/           All seven original Python files, unchanged
pyproject.toml        Core dependencies and optional learning extra
uv.lock              Dependency lock
```

Start in `agent.py`, then read [the AI guide](docs/AI_GUIDE.md). Add focused
modules as you actually need them: constraints, probabilities, models, training,
and evaluation. There is intentionally no empty framework for each of these.

## Current game contract

The historical class name `MinesweeperAI` refers to the **game**, not a solver.
Import it from `minesweeper_ai.game`. Default board: 9 x 9, ten mines. Other
dimensions are accepted if every possible opening leaves room for ten mines
outside the safe 3 x 3 region. Mine count is currently a module constant.

| API | Meaning |
| --- | --- |
| `game.board[y][x]` | Visible values: -1 covered, 0..8 clue, 10 hit mine |
| `game.available_actions()` | Covered coordinates as `(x, y)` |
| `game.play_step((x, y))` | Reveal; return -1 loss, 0 ongoing, 1 win |
| `game.get_observation()` | Float32 array `(2, height, width)`: clue / 8 and covered mask; terminal mine encoded as 1 in channel 0 |
| `game.step((x, y))` | Return `(observation, reward, status)`; rewards -1 loss, 0.05 safe move, 1 win |
| `game.reset()` | Fresh covered board; mines placed on first reveal |

Use `terminal = status != 0` for learning. Never use the signed status directly
in `1 - done`. Pick only covered cells, and reset after a terminal result;
invalid moves raise `ValueError`. `game.mines` is hidden ground truth: do not
pass it to the agent or use it to choose moves.

Once you implement `choose_action`, this is enough to connect it to one game:

```python
import pygame
from minesweeper_ai.agent import Agent
from minesweeper_ai.game import MinesweeperAI

game = MinesweeperAI()
agent = Agent()  # New knowledge for each episode.
try:
    status = 0
    while status == 0:
        visible = tuple(tuple(row) for row in game.board)
        action = agent.choose_action(visible, tuple(game.available_actions()))
        status = game.play_step(action)
finally:
    pygame.quit()
```

This wiring example deliberately stops at your unimplemented method today.
For repeated episodes, create a fresh agent or implement your own reset method.

## Scope of this cleanup

Mine generation, neighbor counting, flood reveal, observation encoding, and
rewards remain based on `game2.py`. The game now has dark ALGORY styling,
keyboard selection, persistent outcome text, a working restart/exit loop,
input guards, and no one-second reset delay. Initialization happens when a
game is constructed, not on import. No solver or training logic was rewritten.

The environment still owns a Pygame window, uses global randomness, and fixes
mine count at ten. Setting `game.render = False` skips action drawing and the
two-FPS action delay; it does **not** make the environment fully headless.
Separating simulation from rendering, configurable mine counts, seeded board
generation, and an evaluation runner are future implementation work.

## Verify the setup

```powershell
uv run python -m unittest discover -s tests -v
```

The checks cover rectangular-board clues/observations, a safe opening, loss,
win, reset, invalid input, impossible dimensions, and the unimplemented agent.
They use Pygame's offscreen driver and do not open a desktop window.
The core setup was verified with Python 3.12.14, NumPy 2.4.4, and Pygame 2.6.1.
