# Phase 3: all three maps

Minimax, Jev, the LLM, greedy and random on `5x5_pillars`, `6x6_walls` and `7x7_ring`. Reuses the
phase-1 solver (`../game.py`, `../solver.py`) and the phase-2 players and prompt (`../phase2/agents.py`,
keys in `../phase2/.env`), without changing them. The presentation story and all tables are in
`../NOTES.md`.

```bash
conda activate 631
python run_maps.py                   # query anything not cached, then evaluate all maps (~5-15 s if cached)
python run_maps.py --no-query        # evaluate from the caches only (free)
python run_maps.py --players jev     # one player; --maps 6x6_walls for one map
```

- `maps.py`: the three layouts and start cells (pursuer top-left, evader bottom-right).
- `evaluate.py`: every metric for one map (exploitability, one-step loss split by pure/mixed-equilibrium
  states, top-move probability, head-to-head vs minimax, full matchup matrix).
- `run_maps.py`: solve each map, query the players, evaluate, print tables across maps.
- `results/<player>_<map>_v1.jsonl`: every answer (the 5x5 ones were copied from phase 2).
  `results/summary.json`: all metrics. `results/run_log.txt`: the last evaluation's tables.

A player missing answers on a map is left out of that map (shown as `-`) instead of stopping the run.

## Status

| | 5x5 | 6x6 | 7x7 |
|---|---|---|---|
| Jev | 840 / 840 | 1,740 / 1,740 | 2,520 / 2,520 |
| LLM | 840 / 840 | 1,740 / 1,740 | 2,520 / 2,520 |

All complete. The first 7x7 LLM run stopped when OpenAI credits ran out
(`results/run_log_credits_exhausted.txt`); the rest was filled in later from the cache.

## Results

| | 5x5 | 6x6 | 7x7 |
|---|---|---|---|
| V\*(start) | 0.603 | 0.461 | 0.305 |
| pursuer capture vs minimax evader: minimax / LLM / Jev | 98% / 96% / 18% | 93% / 78% / 1% | 76% / 37% / 0% |
| evader exploitability: greedy / LLM / Jev / random | 30 / 38 / 49 / 51% | 36 / 53 / 54 / 57% | 33 / 33 / 55 / 57% |
| evader steps vs minimax pursuer: minimax / LLM / Jev | 11.7 / 10.7 / 6.9 | 16.8 / 11.6 / 8.2 | 23.7 / 17.6 / 9.5 |

The LLM stays well ahead of Jev, and Jev slides toward random as maps grow. Neither model
randomizes where the equilibrium does. Their probabilities make the evader less exploitable and make
the pursuer worse, compared with always playing their top choice. On 7x7 the LLM pursuer catches the
minimax evader 37% of the time, but its top choice alone gets 75% (minimax: 76%).
