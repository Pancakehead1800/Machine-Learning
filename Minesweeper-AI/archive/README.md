# Historical experiments

These seven original Python files were moved here unchanged. They are reference
material, not supported entry points or a working AI. The active game is now
`../minesweeper_ai/game.py`, based on `legacy/game2.py`.

| Original file | What it contains | Why it is archived |
| --- | --- | --- |
| `game.py` | First game with reveal/flag rewards | Human loop passes strings where integers are expected; reset does not restore the safe-cell counter; mine-exclusion expression has misplaced parentheses. |
| `game2.py` | Newer reveal-only game and observation adapter | Original snapshot of the active game's starting point. |
| `agent.py` / `model.py` | First dense Q-learning experiment | Nonexistent `Minesweeper` imports; fixed 81-cell assumptions; expects flag API absent from game2. |
| `agent2.py` / `model2.py` | Second dense Q-learning experiment | Old import paths; terminal codes used as numeric done masks; next-state targets include illegal actions; GPU tensor placement is inconsistent. |
| `extra.py` | Standalone CNN probability demo | Disconnected from real gameplay; `~mines` on uint8 produces 254/255, not binary safe targets. |

The second trainer also lacks a separate target network. Its input/output sizes
are chosen when constructed, so a saved dense model does not accept arbitrary
board dimensions. Checkpoint paths differ between versions and depend on the
working directory. Do not treat old weights or reported rewards as validated.

No archived algorithm was repaired or migrated into the new agent. If you reuse
an idea, implement it deliberately in the active package and test it first.
