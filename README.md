# Pursuit-evasion: milestone 1 (bare minimum)

Exact equilibrium of a small simultaneous-move pursuit-evasion game, plus exploitability of
baseline policies. No Jev/LLM yet: every policy is just an array of action probabilities per
state, so Jev's `Choice` probabilities can be scored with the same functions later.

```bash
conda activate 631        # needs numpy + scipy
python run.py             # ~3 s; prints tables, writes results/
```

## Game

- 5x5 map with 4 pillars (`#`), 21 open cells, 420 states (pursuer cell, evader cell).
- Both move at the same time. Evader: stay/up/down/left/right (5). Pursuer: those plus the
  4 diagonals (9). Moving into a wall means staying put.
- Capture when they end on the same cell or swap cells.
- Zero-sum payoff to the pursuer: `gamma**(k-1)` if caught on step k (gamma = 0.95), 0 if never.
  Discounting makes the equilibrium stationary (one policy per state), which is what Jev outputs.
  Capture rate and capture time are reported for 30-step episodes.

### Why the pursuer gets diagonals (change from the proposal)

With the same 4-direction moves for both players, the solver gives **V\* = 0 in every state**:
the evader is never caught and never needs to randomize. The reason: the pursuer ends up on one
cell per step, and on a 4-neighbor grid (no triangles) the evader always has a move the pursuer
can't reach this step, unless it's in a dead end, in which case the pursuer just walks in and
captures for sure. So any map with a loop is a guaranteed escape, and every state's equilibrium
is pure. A larger capture radius (adjacent counts as caught) didn't fix this either. The game
needs a pursuer that is faster in some way. With diagonals, V\* = 0.60 from the start and 16%
of states require a mixed strategy (no single move guarantees the value) (e.g. pursuer directly above the cornered evader: each side
picks one of two moves 50/50). Set `PURSUER_MOVES = "4"` in `run.py` to reproduce the degenerate case.

## Method

- `solve_matrix_game`: LP per state (`scipy.optimize.linprog`, HiGHS), with a pure saddle-point shortcut.
- `shapley`: Shapley value iteration, `V(s) <- val(Q_s(V))`, until it stops changing (41 sweeps, ~2 s).
- `best_response`: fix one player's policy; the other faces an MDP, solved by value iteration.
- `exploitability`: pursuer policy: `V* - V_BR`; evader policy: `V_BR - V*`. 0 = equilibrium.
- `capture_stats`: exact state-distribution propagation over 30 steps (no sampling).

Checks: minimax exploitability is 0 for both players; the LP solves rock-paper-scissors and a known
2x2 game; exact capture stats match a 20k-episode Monte Carlo run; simulated E[gamma^(k-1)] under
the minimax pair is 0.604 vs V\* = 0.603.

## Results (5x5_pillars, pursuer starts top-left, evader bottom-right)

Exploitability (in value units; V\*(start) = 0.603):

| policy | from start | mean over states | max |
|---|---|---|---|
| pursuer minimax | 0.000 | 0.000 | 0.000 |
| pursuer greedy | 0.603 | 0.671 | 0.837 |
| pursuer random | 0.598 | 0.658 | 0.741 |
| evader minimax | 0.000 | 0.000 | 0.000 |
| evader greedy | 0.121 | 0.124 | 0.164 |
| evader random | 0.202 | 0.224 | 0.288 |

Capture rate / mean steps (30-step episodes):

| pursuer \ evader | minimax | greedy | random |
|---|---|---|---|
| minimax | 97.8% / 11.7 | 99.2% / 10.3 | 100% / 6.2 |
| greedy | 98.1% / 11.9 | 98.8% / 10.6 | 100% / 5.4 |
| random | 5.7% / 29.4 | 5.3% / 29.4 | 53.8% / 23.1 |

Takeaway: greedy pursuit does as well as minimax against the minimax evader (98% capture), but it
is maximally exploitable: its exploitability equals V\*, i.e. an evader that knows it is coming
is never caught. Doing well against one opponent is not the same as being close to equilibrium,
which is why exploitability is the main metric.

## Files

- `game.py`: map, rules, transition table, random/greedy baselines
- `solver.py`: matrix-game LP, Shapley iteration, best response, exploitability, capture stats
- `run.py`: the milestone-1 experiment; writes `results/5x5_pillars.json` and `results/5x5_pillars_minimax.npz`

## Next

1. Jev agent: one `Choice` per state over that player's moves; its probabilities fill an
   `(states, actions)` array, which goes straight into `exploitability()`.
2. More maps (6x6, 7x7) and the LLM baseline.
