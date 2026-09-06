# Snake AI — learning workspace

A working Snake environment and one baseline Q-learning agent, with space to
build your own neural-network class. The configurable multi-layer model is
intentionally **your next project**, not an implementation hidden in this cleanup.

## Run

From this folder, with Python 3.12+ and [uv](https://docs.astral.sh/uv/) installed:

```powershell
uv sync
uv run python -m snake_ai
```

Space switches between watching and fast training (the view freezes in fast mode).
Escape or closing the window exits. The board still has its original 16 × 12 cells;
the view draws them at twice the size, with scores outside the play area.

```powershell
# A short run without opening a window or saving weights
uv run python -m snake_ai --headless --games 5 --no-save

# Load the saved baseline weights
uv run python -m snake_ai --resume

# Run the focused checks
uv run python -m unittest discover -s tests
```

Runs start fresh by default. The best weights from the current run are saved to
`checkpoints/lookahead-loop-v1.pth`, relative to this project, unless `--no-save`
is used. A new run can overwrite that file; copy a checkpoint you want to keep.
`--resume` restores weights only, not replay memory, optimizer, exploration, or
score history. Change the checkpoint name when changing feature meanings or
architecture; equal input counts do not guarantee compatible observations.

## Where to work

| File | Responsibility |
| --- | --- |
| `snake_ai/model.py` | **Start here:** existing single-hidden-layer network and your model-class TODO |
| `snake_ai/features.py` | Ordered observation names and state encoding |
| `snake_ai/agent.py` | Construct the model, select actions, and manage replay memory |
| `snake_ai/trainer.py` | Q-learning loss and optimizer update |
| `snake_ai/config.py` | Shared training defaults and checkpoint location |
| `snake_ai/game.py` | Movement, collisions, food, and rewards |
| `snake_ai/ui.py` | Pygame drawing and ALGORY color palette |
| `snake_ai/__main__.py` | Command-line options and training loop |

Suggested reading order: game → features → model → agent → trainer → training loop.

## Your model-class project

1. Decide how your constructor represents input width and hidden-layer sizes.
2. Build the layers in `model.py`, replacing or keeping the baseline for reference.
3. Make `forward` handle both a single observation and a batch. Output three raw
   Q-values per observation: **straight, right, left**.
4. Connect your class at the marked construction line in `Agent.__init__`.
5. Add features in `features.py`, keeping `FEATURE_NAMES` in the same order as
   the returned values. The agent currently derives input width from those names.
6. Use a new checkpoint filename and try a short run before a long experiment.

No layer-builder class, feature-selection framework, or architecture search is
implemented yet. Those decisions are left open for you.

## What was consolidated

The old `agent.py`, `agent_15.py`, and `agent_19.py` repeated the agent and training
loop. There is now one agent and one observation function. The active baseline
retains `agent.py`'s 15 observations: danger one and two cells ahead/left/right,
four heading flags, four food-direction flags, and a recent-position loop flag.
History is now recorded once per move and cleared between games.

The removed experiments remain recoverable in Git history. Their ideas were:

- `agent_15.py`: 11 immediate-danger/heading/food flags plus four straight-line
  clearance counts (left/right/up/down, looking up to five cells).
- `agent_19.py`: those 15 values plus four capped flood-fill space estimates.

Neither variant is selected by changing an input-size number. Reintroduce the
features you want in the shared encoder. Old checkpoints were stored outside
this folder under `AI-Projects-venv/SnakeModel`; they have not been moved or
automatically loaded because the two 15-input encodings meant different things.

Cleanup also removes the unused plotting helper, declares PyTorch as a dependency,
detaches Q-learning targets, fixes mutable game-history snapshots, and handles a
completely filled board. Reward shaping and the exploration schedule otherwise
remain a learning baseline, not a claim of strong playing performance.

## Ideas for later

- Compare your architectures using identical seeds and a separate evaluation run.
- Add a human-play mode, then compare your score with the trained agent.
- Visualize the three action Q-values next to the board to see decisions unfold.
