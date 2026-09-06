# Building your own Minesweeper AI

## A useful direction

My recommendation for this project is **logical deduction, then exact mine
probabilities, then an optional learned policy**. That progression gives you
something understandable to debug, measurable improvements, and a strong
comparison for any neural network. These are proposed implementations; the
cleanup supplies none of them.

Minesweeper is partly a reasoning problem and partly a decision under
uncertainty. Some visible positions force a safe move; others admit multiple
hidden boards and require a guess. A loss does not by itself prove the solver
is wrong. Likewise, a lucky win does not prove the reasoning was sound.

| Approach | What you learn | Main limitation | Suggested order |
| --- | --- | --- | --- |
| Uniform random legal move | Environment integration and baselines | Ignores clues | First |
| Local logical rules | Sets, invariants, propagation | Misses deductions involving several clues | Second |
| Subset inference | Knowledge representation | Still incomplete | Third |
| Constraint search + probabilities | Backtracking, counting, conditional probability | Exponential search in large connected frontiers | Main solver |
| Probability + lookahead | Sequential decisions and information | Expensive; survival is not eventual victory | Extension |
| Convolutional probability model | Supervised learning and calibration | Approximation can violate exact logic | Optional ML path |
| Deep Q-learning | Reinforcement learning and exploration | Training cost, unstable targets, sparse wins | Later experiment |

## 1. Define what the agent is allowed to know

Use the visible board and legal actions in `minesweeper_ai/agent.py`. Coordinate
tuples are `(x, y)`, but arrays are indexed `[y][x]`. Covered cells are -1;
revealed zeroes and covered cells are different information. Neighbors include
diagonals. A mine hit (10) ends the episode.

The current environment reveals a safe neighborhood on the first move by
placing mines outside that neighborhood. Opening policy therefore affects the
board distribution. Use the same opening and generation rules when comparing
agents. The total mine count (currently ten) is public game configuration and
can later be supplied explicitly to an agent. The positions in `game.mines`
must never be used for action selection.

Your first implementation exercise: choose uniformly from legal actions.
Run complete episodes, count wins, and verify every action was legal. This is
a baseline to beat, not the intended final AI. Keep model/training machinery
out of it.

## 2. Deduce moves from individual clues

Represent information as a set of unresolved cells and a remaining mine count.
For a revealed clue `k`, subtract adjacent mines that you have **proved**, then
collect its unresolved neighbors as `U`. If the remaining count is zero, `U`
is safe. If it equals `len(U)`, every cell in `U` is a mine. Record deductions
and simplify affected constraints until nothing new follows. These are the
core knowledge rules explained in [Harvard's Minesweeper project](https://cs50.harvard.edu/ai/projects/1/minesweeper/).

Exercise: sketch a clue of 2 touching one proved mine and one unresolved cell.
Explain why the unresolved cell is a mine. Then sketch a clue of 1 touching
one proved mine and three unresolved cells; those three are safe.

Implement the neighbor helper first and check corner, edge, and interior
cells. Track `known_safe` and `known_mines` as disjoint sets. A suspected mine
is not a proved mine. This game has no flag action: keep proved mines in the
agent's memory and avoid revealing them.

## 3. Combine clues with subset inference

Suppose two constraints are `{a, b} = 1` and `{a, b, c} = 1`. Subtracting the
first from the second proves `c` is safe. If the larger count were 2 instead,
`c` would be a mine. More generally, when one cell set is contained in another,
subtract both its cells and its count. This is the subset rule described by
[Harvard](https://cs50.harvard.edu/ai/projects/1/minesweeper/).

Choose a canonical representation such as an immutable cell set plus count,
so duplicate constraints are easy to reject. Only repeat propagation when
knowledge changes; otherwise it is easy to create an endless inference loop.
Treat negative counts, counts larger than their sets, or conflicting facts as
bugs to investigate. Do not quietly guess through inconsistent knowledge.

Milestone: on hand-written boards, return both a safe coordinate and a short
explanation of the constraints that prove it. Add explanation output only
after the basic `choose_action` contract works.

## 4. Search the remaining possibilities

Assign a binary variable `m_i` to each unresolved frontier cell: 1 means mine.
Every clue supplies an equation `sum(m_i for i in U) = remaining_count`.
Try assignments with backtracking. Prune a branch when assigned mines exceed
a clue's count or when even all remaining variables cannot reach that count.
This constraint formulation and backtracking approach are described in
[Chris Studholme's Minesweeper project](https://www.cs.toronto.edu/~cvs/minesweeper/).

The frontier is the unresolved region next to revealed clues. Split it into
components connected through shared constraints. Search each component instead
of enumerating every covered cell on the board. Components are locally
separable, but the total remaining mine count still couples them.

If a cell is safe in every valid full-board assignment, it is proved safe.
Otherwise count how often it is mined. Under a uniform prior over boards
consistent with the generation rules, its probability is:

```text
P(cell is a mine | observations)
    = compatible full boards with a mine at that cell / all compatible full boards
```

Do not assume every frontier assignment has equal probability when it leaves
different numbers of mines for the untouched region. If `U` unconstrained
cells must contain `r` remaining mines, that frontier assignment has
`binomial(U, r)` possible completions. Use zero weight when `r` is invalid.
This weighting is a direct counting consequence of the stated uniform prior.

For example, with four untouched cells, a frontier assignment leaving one mine
has four completions, while one leaving two mines has six. Weighting both
frontier assignments equally would distort the probabilities. For multiple
components, combine counts by their mine totals (a small dynamic program), then
apply the untouched-region weight. Untouched cells are symmetric under this
prior, so each receives the weighted expected untouched mine count divided by
the number of untouched cells.

A satisfying assignment alone is not a probability estimate. Likewise, uniform
sampling of search branches need not sample boards uniformly. If you later
approximate counting, explain the sampling distribution, time budget, and
uncertainty; label sampled probabilities as estimates.

Milestone: compare your counts against exhaustive full-board enumeration on
tiny synthetic constraint fixtures. Give large components a search budget;
report when a decision uses a fallback instead of an exact result.

## 5. Choose guesses deliberately

Start by minimizing mine probability. It maximizes the chance of surviving
the next reveal, but need not maximize the chance of eventually winning.
For ties, explore which safe reveal is likely to expose useful constraints.
One possible extension is one-step lookahead: enumerate possible revealed
clues, weight them by their probabilities, and estimate the deductions each
would permit. Treat mine outcomes as losses in any expected-utility score.

Information gain and expected number of newly proved safe cells are possible
heuristics, not guarantees of optimal play. Compare them empirically against
minimum-risk guessing at the same computation budget. This is a proposed
extension, rather than an implemented feature or promised improvement.

## 6. Optional: learn a probability map

A fully convolutional network can accept board-shaped input channels and emit
one mine logit per cell. Unlike a flattened dense layer, it need not fix input
width and height in its weights. The [original fully convolutional networks
paper](https://arxiv.org/abs/1411.4038) explains spatial prediction; adapting that
idea to this game is a project design choice. Different shapes still need
separate batches or padding with a valid-cell mask, and accepting a shape does
not guarantee good predictions on it.

Possible inputs: nine one-hot clue channels, a covered-cell mask, and a public
mine-density or remaining-mine feature. Do not accidentally encode hidden
positions. Use simulated hidden positions only as training labels. Train a
binary classification loss on covered cells, and mask revealed cells out of
action selection. Decide whether your target is **mine** or **safe** and keep
that convention consistent everywhere.

Collect states from actual play; independent random reveals do not reproduce
the sequence of openings and flood reveals the model will face. Split data by
underlying board/episode, so nearby states from the same board do not leak
across training and evaluation. Include multiple sizes and densities when the
environment supports them. Start by measuring log loss, Brier score, and
calibration on held-out covered cells, then measure complete-game wins.

A sensible hybrid: exact logic handles proved moves; a model ranks guesses
when reasoning stalls. Measure whether it improves the probability solver.
The archived CNN demo is not a validated starting model: its uint8 bitwise
complement creates targets of 254/255 instead of 0/1.

## 7. Optional: learn decisions with DQN

Q-learning estimates future discounted reward for taking an action in a state.
The update target has the form:

```text
target = reward + gamma * (1 - terminal) * max_legal_a Q_target(next_state, a)
```

For terminal states use just the reward, without a next-action maximum. Here
`terminal = (status != 0)`, because this game's status is -1/0/1. Build replay
memory, exploration, and a separate target network; PyTorch's [DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)
explains these pieces. Mask illegal cells in both behavior selection and
next-state targets. If you use a GPU, gather indices, rewards, terminal masks,
and network outputs must be on compatible devices.

A convolutional Q-map is a possible way to remove the old dense networks'
fixed shape. Reward design still matters: the existing small safe-click reward
can favor accumulating clicks rather than directly optimizing wins. Track win
rate independently of reward, and compare against the logical solver before
interpreting an increasing training reward as success.

I would implement this only after the earlier baselines. Minesweeper offers
exact clues; asking a network to rediscover basic logic makes debugging and
performance attribution harder. A trained policy also cannot eliminate guesses
where the visible information is insufficient.

## 8. Make the results convincing

Before long training runs, future environment work should separate rendering
from simulation and introduce explicit seed and mine-count configuration.
`render = False` currently skips per-action drawing/delay but still creates a
window. The current game always uses ten mines, so changing board size also
changes density. Label comparisons accordingly.

Use fixed evaluation seeds, an identical opening policy, and held-out boards.
The same random seed with different first clicks does not imply the same board
under this generator. Record seed, dimensions, mine count, opening policy,
agent settings, outcome, and moves. Keep training and evaluation randomness
separate. Use deterministic tie-breaking or record its seed too.

Report wins / games, a binomial confidence interval, average decision time,
fraction of moves proved safe, fraction requiring guesses, and the number of
search-budget fallbacks. For a rough uncertainty check, the win-rate standard
error is `sqrt(p * (1 - p) / n)`; use a Wilson interval for actual reporting,
especially near zero or one. Do not tune repeatedly on the final test set.

Build meaningful tests around deductions, not around internal implementation:

- Local and subset cases with expected safe/mine conclusions.
- Tiny enumeration cases with known probabilities and global mine counts.
- Impossible constraints detected explicitly.
- Two different hidden boards giving the same visible state produce the same
  decision for the same agent state and randomness.
- Rectangular boards preserve `(x, y)` versus `[y][x]` correctly.
- Reset clears learned episode knowledge; terminal transitions do not bootstrap.

An effective final demonstration would show the board, the chosen cell, why a
move is proved safe or its estimated risk, and a compact comparison against the
random baseline. Build it in milestones: playable baseline -> sound deductions
-> exact probabilities -> reproducible evaluation -> optional learning. Each
stage should have evidence before you add the next.
