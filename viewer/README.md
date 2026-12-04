# Replay viewer

Watch games in the terminal, played from the saved Jev/LLM answers in `../phase3/results/`
(no API calls). Each turn both players draw a move from their strategy for the current position at
the same time. The side panel shows the strategy each player drew from next to the equilibrium's
(▶ = the move it played) and its one-step loss there.

```bash
conda activate 631
python replay.py                                              # LLM pursuer vs Jev evader, 5x5, 3 games
python replay.py --map 6x6_walls --pursuer minimax --evader llm --games 5
python replay.py --pursuer jev --evader greedy --delay 0.3 --random-start --seed 7
```

Options: `--map` (5x5_pillars, 6x6_walls, 7x7_ring), `--pursuer` / `--evader` (minimax, jev, llm,
jev-argmax, llm-argmax, greedy, random), `--games`, `--delay` (seconds per turn), `--horizon` (default 30),
`--random-start`, `--seed`. Ctrl+C stops. At the end it prints the tally next to the exact expectation.

Needs a terminal about 90 columns wide. The LLM can't play on 7x7 until its missing answers are filled in.
