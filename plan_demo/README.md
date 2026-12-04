# Multi-move plans: can a slower model escape by planning ahead?

In the real-time demo (`../real_time_demo/`) the LLM evader gets one move per ~0.55 s call while Jev
moves every ~0.1 s, so the LLM is outpaced. Here the evader decides a **plan**: one call returns a sequence
of up to K moves, carried out one every `--step-time` seconds (default 0.1 s, about Jev's pace). Jev, the
pursuer, still makes one move per decision.

Two modes (`--mode`):
- `pipeline` (default): while one plan is being carried out, the next is already being planned, starting
  from where the current queue will leave the evader. At most one plan's worth of moves is queued ahead.
  If planning takes less time than walking a plan, the evader never stops.
- `think-then-act`: plan (standing still), carry out the whole plan, then plan again.

The LLM is told the rules, that the pursuer moves about every `--pursuer-rate` s (default 0.1), the plan
length and pace, and how its mode works. It replies with comma-separated moves. Controls
(`--evader random` / `still`) "think" for `--control-latency` seconds and then return random legal moves
or stays, so they have the same timing as the LLM with no intelligence.

Everything here only imports from `../real_time_demo/` (rules, Jev, maps) and the study phases; nothing
there was changed. `--layout mazes` with game g = maze variant g uses the same mazes as
`real_time_demo/size_sweep.py`, so `compare` can put the single-move results next to the planners.

```bash
conda activate 631
python plan_demo.py live --size 15 --layout mazes --variant 1                 # watch a game
python plan_demo.py sweep --layout mazes --games 4                            # LLM planner
python plan_demo.py sweep --layout mazes --games 4 --evader random --control-latency 0.9
python plan_demo.py compare --layout mazes                                    # side by side
python plan_demo.py sweep --layout mazes --mode think-then-act --plan-len 10  # other settings
python test_plan.py                                                           # offline checks
```

Results are saved per setting in `results/plan_<layout>_<mode>_K<K>_step<step>_<evader>.jsonl`. Rerunning
a sweep only plays games that aren't saved yet.

## Results: pipeline mode, plans of 5, a move every 0.1 s, 30 s games, 4 mazes per size

The LLM (`gpt-5.4-nano`, reasoning none) takes a median 0.68 s per 5-move plan in these games, so it moves
about 5.5 times per second instead of ~1.8 with single moves (Jev: ~8). The random planner gets the same
0.68 s thinking time. The last three columns are `real_time_demo` runs on the same mazes.

| map | LLM planner | random planner | LLM, 1 move per call | still | wander |
|---|---|---|---|---|---|
| 7x7 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| 11x11 | 1/4 | 1/4 | 1/4 | 1/4 | 1/4 |
| 15x15 | 3/4 | 2/4 | 2/4 | 1/4 | 1/4 |
| 19x19 | 2/4 | 2/4 | 2/4 | 2/4 | 2/4 |
| 23x23 | 2/4 | 1/4 | 2/4 | 2/4 | 3/4 |
| **survived** | **8/20** | 6/20 | 7/20 | 6/20 | 7/20 |
| **mean survival** | **18.5 s** | 15.7 s | 16.4 s | 12.9 s | 14.4 s |

- **The LLM planner does best on both totals, but not by a reliable margin.** Maze by maze it lasted
  longer than the random planner on 8 mazes and shorter on 6 (sign test p = 0.79). Against the evader
  that never moves: 11 longer, 5 shorter (p = 0.21).
- Planning roughly triples how often the LLM moves, but the extra moves alone don't separate it from a
  random planner with the same timing.
- To tell a real but small edge from noise, it needs more games (e.g. `--games 10`, the same 10 mazes for
  the LLM planner and the random planner), or another setting: longer plans
  (`--plan-len 10`), `think-then-act`, or open maps where Jev doesn't get lost (`--layout pillars`).

## Files

- `planners.py`: the plan prompt, `LLMPlanner` (OpenAI-compatible chat), `RandomPlanner` (controls), `parse_plan`.
- `plan_engine.py`: the real-time game with a planning evader (both modes).
- `plan_demo.py`: CLI (`live`, `sweep`, `compare`) and the terminal view.
- `test_plan.py`: plan parsing, the mode timing (each plan starts where the previous one ends; pipeline
  plans while walking), and the LLM planner against a fake server.
