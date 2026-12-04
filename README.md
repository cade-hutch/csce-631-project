# Do LLM Agents Randomize Like an Equilibrium? Mixed Strategies in Simultaneous-Move Pursuit-Evasion

Code and data for the CSCE 631 (Fall 2026) final project. The repository holds the game, the exact solver, every
model answer the report uses, and the scripts that turn them into the report's tables and figures.

**Research question.** On small gridworlds with simultaneous moves, how close are the mixed strategies of Jev
(TypeSafe's decision model) and an LLM (`gpt-5.4-mini`) to the minimax equilibrium, measured by exploitability and
capture time?

**Short answer.** Not close. Neither model randomizes where the equilibrium does. With the base prompt, in states that
require mixing, the LLM's top-move probability drops by at most 0.11 and Jev's by at most 0.05, against 0.26–0.36 for minimax. The LLM
beats Jev but is no better than a greedy heuristic. Telling the models that their probabilities are played as a
mixed strategy makes the LLM more decisive, not more random.

## Contents

1. [Repository layout](#repository-layout)
2. [Setup](#setup)
3. [Reproducing the results (no API calls)](#reproducing-the-results-no-api-calls)
4. [Querying the models again](#querying-the-models-again)
5. [What can and can't be rerun](#what-can-and-cant-be-rerun)
6. [The study in brief](#the-study-in-brief)
7. [The game and solver (phase 1)](#the-game-and-solver-phase-1)

## Repository layout

Each folder has its own `README.md` with the details, options and results of that part.

| folder | what it is | report |
|---|---|---|
| `game.py`, `solver.py`, `run.py`, `results/` | The game, the exact solver (Shapley value iteration, one LP per state), best response, exploitability and capture statistics. `run.py` checks the solver on the 5x5 map. | §3.1–3.3 |
| `phase2/` | The two models as players: the prompt, Jev and LLM clients, the answer cache, answers to policies. First results on 5x5. | §3.4 |
| `phase3/` | All three maps (5x5, 6x6, 7x7): every metric, and the numerical check of the one-step-loss bound (`check_bound.py`). | §4.1–4.3, App. A |
| `uncertainty/` | LLM and Jev reruns, and bootstrap confidence intervals over states. | §4.5, App. D |
| `ablation/` | Prompt v2, which tells the models their probabilities are played as a mixed strategy. | §4.4 |
| `figures/` | Every figure in the report, made from the saved results. | all figures |
| `real_time_demo/` | Real-time play without turns, where a faster model moves more often. | §5.1 |
| `plan_demo/` | Real-time play where the LLM evader answers with a multi-move plan. | §5.1 |
| `phase4/` | The exit game (the evader wins by reaching an exit), its solver, and the position quiz. | §5.2 |
| `real_time_viewer/` | Terminal viewer for the exit game, live or turn-based, with a log of every game played. | §5.2 |
| `viewer/` | Terminal replay of games from the saved phase-3 answers. Not used in the report. | – |

Saved data lives in each folder's `results/`:
- Model answers are JSONL, one line per (state, role), with the probabilities, model snapshot, tokens, latency and
  prompt version. File names follow `<player>[-r<run>]_<map>_<prompt version>.jsonl`.
- Summaries are JSON, next to a `run_log*.txt` with the printed tables.
- Solved exit games are cached as `.npz` in `phase4/results/`.

## Setup

Python 3.13 with these packages (versions used for the report):

```bash
conda create -n 631 python=3.13 && conda activate 631
pip install numpy==2.5.3 scipy==1.18.1 matplotlib==3.11.2 openai==3.13.0 typesafe-sdk==0.7.2 \
            python-dotenv==1.2.4 rich==15.0.0 httpx2==2.12.0
```

- NumPy, SciPy and Matplotlib are enough to reproduce every table and figure.
- `openai`, `typesafe-sdk` and `python-dotenv` are needed only to query the models again.
- `rich` is for the terminal demos and viewers, and `httpx2` for the offline tests.

API keys are needed only to query the models again. Put them in `phase2/.env`, which is not in the repository:

```
OPENAI_API_KEY=...
TYPESAFE_API_KEY=...
```

The real-time demo can also use other OpenAI-compatible providers. Their keys go in `real_time_demo/.env` (see
`real_time_demo/.env.example`).

## Reproducing the results (no API calls)

Every script reads the saved answers, so none of these makes an API call. Run them from the repository root; the
whole set takes a few minutes. The scripts rewrite their own summaries and logs in `results/`, and the numbers
should come out the same (apart from timings).

| step | command | report |
|---|---|---|
| Solver checks on 5x5 | `python run.py` | §3.2, App. B |
| All phase-3 metrics, all maps | `python phase3/run_maps.py --no-query` | §4.2–4.3, Table A2 |
| One-step loss bounds exploitability | `python phase3/check_bound.py` | Prop. 1, Fig. A2 |
| Bootstrap intervals over states | `python uncertainty/state_bootstrap.py` | Table A3, Fig. A4 |
| LLM reruns, 5x5 | `python uncertainty/run_replicates.py --no-query` | §4.5 |
| LLM reruns, 7x7 | `python uncertainty/run_replicates.py --no-query --map 7x7_ring --replicates 2` | §4.5 |
| Jev rerun, 5x5 | `python uncertainty/run_replicates.py --no-query --player jev --replicates 2` | §4.5 |
| Prompt ablation | `python ablation/run_ablation.py --no-query --maps 5x5_pillars 7x7_ring` | §4.4 |
| Exit-game quiz | `python phase4/quiz.py --summary` | §5.2 |
| Exit-game solver tables | `python phase4/solve_exits.py` and `python phase4/solve_exits.py --scan` | §5.2 |
| All figures | `python figures/make_figures.py` (~30 s; `--only 3 4` for some) | all figures |

The 7x7 rerun needs `--replicates 2`: 7x7 has two LLM runs, and the default of three makes the script report the
third as missing.

`figures/README.md` maps each figure file to its number in the report.

Offline tests (fake LLM server, no keys needed):

```bash
python phase4/test_exits.py
python phase4/test_quiz.py
python real_time_demo/test_rt.py
python plan_demo/test_plan.py
python real_time_viewer/test_view.py
```

## Querying the models again

Drop `--no-query` from the commands above to ask for any answers that aren't cached yet. Answers are saved as they
arrive, so an interrupted run picks up where it stopped. To query from scratch, move the JSONL files out of
`results/` first.

What the saved answers used:
- **LLM:** `gpt-5.4-mini-2026-03-17` through the OpenAI Responses API, reasoning effort low, default temperature, a
  strict JSON schema with one probability per legal move, `store=false`. Queried 2026-11-26 to 2026-11-30.
- **Jev:** `jev-1.14.0` through the TypeSafe `system_one` endpoint, one Choice question per state. Queried in the same
  period.
- Every query is independent, with no conversation history. The prompts are in `phase2/agents.py`
  (`FRAMING["v2"]` is the ablation's extra paragraph) and in Appendix C of the report.
- Section 5 used `gpt-5.4-nano-2026-03-17` through the Chat Completions API (reasoning effort none or low), queried
  2026-11-28 to 2026-12-03.

Cost of the main study:
- **LLM:** 13,500 calls, 5.8M input and 13.9M output tokens (mostly reasoning), about $54 at list prices.
  4,670 of the 7x7 calls used OpenAI's flex tier (half price, slower; each answer records its tier).
- **Jev:** 9,300 calls, 6.4M input and 0.43M output tokens.

Failed calls are not saved; rerunning the script asks for them again. The final data has no missing answers.
`phase3/results/run_log_credits_exhausted.txt` is the log of the first 7x7 LLM run, which stopped when the API
credits ran out and was filled in later.

## What can and can't be rerun

- **Deterministic:** every metric, given the saved answers. The solver, best responses, exploitability and capture
  statistics are computed exactly, with no sampling. Bootstrap and permutation tests use seed 0.
- **Not exactly reproducible:** the answers themselves.
  - The LLM samples, and no sampling seed was set. Runs of the same prompt agree on the top move in 60–86% of
    states (§4.5).
  - Hosted models can change or be retired.
  - Jev is nearly, but not exactly, deterministic: only 23 of 840 rerun answers are bit-identical, though the top
    move agrees in 88–93% of states.
- **Live demos** (`real_time_demo/`, `plan_demo/`, `real_time_viewer/` in live mode) depend on network latency at the
  time they run.

## The study in brief

**Game.** Two players move at the same time on a grid. The pursuer has 9 moves (stay, 4 directions, 4 diagonals) and
the evader 5. Capture happens when they land on the same cell or swap cells. The game is zero-sum, and the pursuer's
payoff is γ^(k−1) for a capture on step k (γ = 0.95), 0 if it never happens. There are three maps: `5x5_pillars`,
`6x6_walls` and `7x7_ring`. In 12–16% of states no single move guarantees the value, so the equilibrium has to mix.

**Players.** Each model answers one question per (state, role) with a probability for every legal move, and those
probabilities are its mixed strategy. 22,800 answers in total. The baselines are minimax (the reference), greedy
(move toward or away from the opponent) and random.

**Metrics.**
- **Exploitability:** what a best-responding opponent gains over V\*, from the start state.
- **One-step loss:** how much worse than V\*(s) a state's strategy does against the worst reply. It doesn't depend
  on which equilibrium you compare to, and it provably bounds exploitability.
- **Capture against the minimax opponent:** capture rate and time over 30 steps, computed exactly.

**Results (first run of the neutral prompt):**

| | 5x5 | 6x6 | 7x7 |
|---|---|---|---|
| V\*(start) | 0.603 | 0.461 | 0.305 |
| pursuer capture vs minimax evader: minimax / LLM / Jev | 98% / 96% / 18% | 93% / 78% / 1% | 76% / 37% / 0% |
| evader exploitability: greedy / LLM / Jev / random | 30 / 38 / 49 / 51% | 36 / 53 / 54 / 57% | 33 / 33 / 55 / 57% |

Mean probability on the top move:

| | states with a pure equilibrium | states that require mixing |
|---|---|---|
| minimax | 1.00 | 0.64–0.74 |
| LLM | 0.77–0.86 | 0.75–0.81 |
| Jev | 0.44–0.58 | 0.46–0.53 |

**Findings.**
- **Neither model mixes like an equilibrium.** Both pursuers shift a little toward mixing where it's required
  (p ≤ .02 on every map), but only 10–27% as much as minimax, and Jev's evader doesn't shift at all.
- **Prompt ablation.** Prompt v2 tells the models their probabilities are played as a mixed strategy. Under v2 the
  LLM commits harder where there is one right move. It never spreads more where mixing is required, and on 7x7 it
  commits there too. Jev's probabilities flatten evenly everywhere.
- **Doing well against one opponent isn't being unexploitable.** Greedy pursuit catches the minimax evader as often
  as minimax does, yet it is 100% exploitable.
- **Pursuer exploitability is all-or-nothing.** Every non-equilibrium pursuer scores 99–100%, which is why one-step
  loss is reported alongside it.
- **Supplementary experiments (§5).** These reward speed or planning instead of mixing. In real time Jev's speed
  wins as pursuer. In the exit game, which needs planning rather than mixing, only the LLM with reasoning plans
  well, at a speed cost that real-time play punishes.

The full tables are in `phase3/README.md`, `uncertainty/README.md` and `ablation/README.md`.

## The game and solver (phase 1)

Files: `game.py` (maps, rules, transition table, greedy and random baselines), `solver.py`, and `run.py` (the 5x5
check; writes `results/5x5_pillars.json` and `results/5x5_pillars_minimax.npz`, ~3 s).

**Method.**
- `solve_matrix_game`: one LP per state (`scipy.optimize.linprog`, HiGHS), skipped when the state has a pure
  saddle point.
- `shapley`: Shapley value iteration, `V(s) <- val(Q_s(V))`, in Gauss–Seidel order until no value changes by more
  than 1e-7 (41–53 sweeps, 2–5 s per map).
- `best_response`: fix one player's policy; the other faces an MDP, solved by value iteration.
- `exploitability`: `V* − V_BR` for a pursuer policy, `V_BR − V*` for an evader policy. 0 means equilibrium.
- `requires_mixing`: no single move guarantees V\*(s). This doesn't depend on which equilibrium the LP returns.
- `capture_stats`: exact propagation of the state distribution over 30 steps, with no sampling.

**Checks.**
- Minimax exploitability is 0 for both players.
- The LP solves rock-paper-scissors and a known 2x2 game.
- Exact capture statistics match a 20,000-episode simulation.
- The simulated discounted payoff of minimax vs minimax is 0.604, against V\* = 0.603.

**Why the pursuer gets diagonals (a change from the proposal).** With the same 4-direction moves for both players,
V\* = 0 in every state: the evader is never caught and never needs to randomize. On a 4-neighbor grid the evader
always has a move the pursuer can't reach this step, unless it is in a dead end, where the pursuer walks in and
captures for sure. So every state's equilibrium is pure, and a larger capture radius doesn't change that. With
diagonals, V\* = 0.60 from the start on 5x5 and 16% of states require mixing. For example, with the pursuer directly
above the cornered evader, each side picks one of two moves 50/50. Set `PURSUER_MOVES = "4"` in `run.py` to see the
degenerate case.

**Baselines on 5x5** (pursuer starts top-left, evader bottom-right). Exploitability is in value units, with
V\*(start) = 0.603:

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

Greedy pursuit does as well as minimax against the minimax evader, but its exploitability equals V\*: an evader that
knows it is coming is never caught. That is why exploitability, not head-to-head results, is the main metric.
