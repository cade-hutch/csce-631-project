# Phase 4: pursuit and escape (exits)

The evader tries to reach an exit (`X`) and the pursuer guards the exits. The grid, moves and capture rule
are the same as in phases 1–3, and capture beats escape on the same step. Everything here is solver-only (no
API calls) except `quiz.py`, which asks Jev and the LLM when you run it. To watch games, use `../real_time_viewer/`.

```bash
conda activate 631
python solve_exits.py            # the viewer's 2 maps: solve (cached in results/), print stats  (~20 s)
python solve_exits.py --scan     # 4 base maps x 8 exit placements x pursuer 8/4 moves            (~30 s)
python solve_exits.py --payoff capture-or-escape [--scan]
python test_exits.py             # offline checks
python test_quiz.py              # offline checks for the quiz (fake LLM server, stub Jev)
```

## Payoff

V is always the pursuer's value, and the pursuer maximizes it, so `best_response`, `exploitability` and
`requires_mixing` from `solver.py` work unchanged.

| payoff | capture | escape | neither |
|---|---|---|---|
| `escape` (default) | 1 | 0 | (1−γ) + γ·V(next) |
| `capture-or-escape` | 1 | −1 | γ·V(next) |

- **`escape`:** the evader gets γ^(k−1) for escaping on step k and 0 if it never escapes, and V = 1 − that.
  Catching the evader and holding it off forever are equally good for the pursuer.
- **`capture-or-escape`:** the original game plus a loss for an escape, so the pursuer has to choose between
  chasing and guarding.

`solver_exits.shapley` is a copy of `solver.shapley`, so that `solver.py` stays untouched. It differs in two
ways. Q comes from `game.q_values`. V starts at the value of the game never ending (1 under `escape`), which
takes about 10 sweeps instead of about 200 and gives the same answer.

## Finding: exits don't create mixed strategies

I expected two exits to create "which exit?" guesses, like a penalty kick. The solver says they almost never
do. Under the `escape` payoff with the 8-direction pursuer, the share of states that need mixing is:

| exits | 7x7 open | 7x7 ring | 9x9 pillars | 9x9 open |
|---|---|---|---|---|
| 1 exit | 0% | 0% | 0% | 0% |
| 2 corners / 2 sides / gates / whole edge | 0–0.8% | 0–1.8% | 0–0.3% | 0–0.5% |
| 4 corners | 6.5% | 1.8% | 3.7% | 4.5% |

The same layouts without exits (the plain chase game) need mixing in 6–12% of states: 7x7 open 9.4%, 7x7 ring
11.7%, 9x9 pillars 6.6%, 9x9 open 6.0%, and 9x7_top 8.9% against 0.3% with its exits. The full exits table is in
`results/scan_escape.txt`.

- **Why:** the pursuer only has to stay between the evader and the exit cell it is going for. That works
  because the evader threatens one exit cell at a time, and the pursuer can always reach that cell in time.
  A guess happens only when the evader threatens two exit cells that the pursuer can't both cover in one
  step. With one-cell moves that is rare (the `KICK` test map builds one on purpose).
- **Theory:** this matches the classic target-guarding problem (Isaacs), whose solution is pure: whoever
  reaches the exit first wins.
- **Other payoff:** under `capture-or-escape`, mixing comes back (4–13%), but only to the plain chase game's
  level. It comes from the old dodging states, not from the exits.
- **Consequence:** this game is a test of *finding the right pure move*, not of mixing.
  - The greedy evader is close to optimal on most layouts: mean exploitability is 0.05 or less, except
    with four corner exits and the 4-direction pursuer.
  - So is the greedy pursuer, except with two far-apart exits and the 8-direction pursuer (0.25–0.37).
- **Outcomes are decided:** from almost any start, the equilibrium outcome is all-or-nothing (escape 100% or
  0%). So a start is interesting when it takes *good* play to get that result.

## Maps (`exit_maps.py`) and fixed starts

Both maps have exits only in the top-left and top-right corners. The pursuer starts top-center and the
evader bottom-center.

| map | mixed states | from the start, turn-based |
|---|---|---|
| `9x9_top` (pillars) | 0.2% | a correct pursuer always holds (V\* = 1); a greedy pursuer can be beaten (exploitability 0.46) |
| `9x7_top` (9x9_top's top 7 rows: 9 wide, 7 tall) | 0.3% | the same as 9x9_top (greedy pursuer exploitability 0.51); shorter games |
| `11x11_top` (3x3 rooms with doors) | 0% | a correct pursuer always holds, and so does a greedy one (exploitability 0) |

From these starts the evader escapes only if the pursuer makes a mistake. On 9x9 that kind of mistake is
easy to make, while on 11x11 simple guarding is enough. Earlier versions (`9x9_sides`, `9x9_corners`, and
`11x11_rooms` with four exits) were dropped: on the first, minimax just sat above the gap the evader needed.
The scan above still covers those layouts.

## Quiz (`quiz.py`)

Watched games mix up who is good with who got the harder positions. The quiz removes that: every player
answers the same fixed positions, one question each, and every answer is scored against the solver (the
method of phases 2–3).

- **Positions** (9x7_top, 40 per role, seed 0, saved in `results/quiz/positions.json`):
  - pursuer: V\* ≥ 0.999 (it can always hold), no mixing needed, and some legal moves give the hold up
    (466 qualify);
  - evader: V\* < 0.999 (it can force an escape), no mixing needed, and some legal moves throw it away
    (1,444 qualify).
- **Safe move:** keeps V\* (within 0.02) against every reply.
- **Scores:** `safe` is whether the move played was safe (an error scores 0). `safe_mass` is the
  probability on safe moves, for players that give probabilities.
- **Conditions:** `jev`, `jev-hd`, `llm-none`, `llm-low`, `llm-low-hd`. Here `-hd` adds hints and
  distances to the prompt. The LLM replies with one move name. Baselines: minimax, greedy, random.

```bash
python quiz.py --dry-run          # one sample request per role and the call count (no API)
python quiz.py --baselines-only   # minimax / greedy / random (no API)
python quiz.py                    # all five conditions: 400 calls (Jev 160, LLM 240)
python quiz.py --summary          # re-print the summary from the saved answers
```

Answers are saved to `results/quiz/answers.jsonl` as they arrive, so a rerun skips what is already answered.
`--retry-failed` asks again where a call failed. The summary is saved to `results/quiz/summary.txt`.

## Files

- `exit_game.py`: `ExitGame` (a `game.Game` with exits), the greedy and random baselines, `escape_stats`
  (one start) and `outcome_probs` (every state), and the start helpers.
- `solver_exits.py`: the `shapley` copy, plus re-exports of the solver functions.
- `exit_maps.py`: the maps, the fixed starts and the scan layouts.
- `solutions.py`: `load_or_solve(map)`, which caches V\*, X and Y in `results/*.npz`.
- `solve_exits.py`: the reports. `test_exits.py`: the rules, a penalty-kick state that must mix, minimax
  exploitability of 0, and the exact outcomes against 20k sampled games.
- `quiz.py`: the position quiz. `test_quiz.py`: its offline checks.
