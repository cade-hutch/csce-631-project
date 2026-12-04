# Real-time viewer: pursuit and escape

This viewer lets you watch the exit game from `../phase4/` live in the terminal: the evader tries to reach
an `X` and the pursuer guards. Every finished game is logged to `results/games.jsonl` for analysis.

```bash
conda activate 631
python view.py --pursuer jev --evader llm                      # real time, 9x9_top, 1 game
python view.py --map 11x11_top --pursuer jev --evader llm --games 3
python view.py --map 9x9_top --clock turns --pursuer jev --evader minimax
python view.py --map 9x9_top --pursuer jev --evader still      # control: a still evader can't escape
python test_view.py                                            # offline checks, no API calls
python replay.py --list                                        # the logged games, numbered from 1
python replay.py 51                                            # replay one, with the solver's verdict per turn
```

## Clocks

- **`--clock real`** (the default): there are no turns. Each player moves the moment its answer arrives, then
  decides again, so speed matters. The limit is `--time-limit`, default 30 s.
- **`--clock turns`**: lock-step. Both players decide from the same position, and the moves are applied
  together. This is the game the phase 4 solver solves, so speed doesn't matter. The limit is
  `--turn-limit`, default 40 turns, and each turn takes at least `--turn-delay` (default 0.6 s) so you can
  follow it.

## Players and outcomes

| player | what it is |
|---|---|
| `jev`, `jev-argmax` | TypeSafe Jev, live. It plays a move drawn from its probabilities (or its top move with `-argmax`). |
| `llm` | An OpenAI chat model, live. The default is `gpt-5.4-nano` with reasoning `none`, the fastest from the real-time demo. |
| `minimax`, `greedy`, `random` | phase 4 policy tables. Each waits `--bot-latency` per move (default 0.12 s, about Jev's speed). |
| `still`, `wander` | controls that never move, or make random legal moves, at `--bot-latency`. |

- **LLM output:** `--llm-output move` asks for one move name, the fastest option and the default on the real
  clock. `probs` asks for a probability for every move (JSON schema) and plays a draw from them, like the
  phase 2–3 study. It is the default with turns.
- **Prompt options** (Jev and the LLM; all off by default, and each game's log records them under `prompt`):
  - `--memory N`: the state also lists `your_last_moves` and `opponent_last_moves`, each player's last N played
    moves, oldest first (for example `"stay at (0, 8), 0.7 s ago"`; with turns, one entry per turn).
  - `--hints`: an exit the pursuer stands on is marked in `exits` (`"(0, 8), the pursuer is standing on it"`),
    and a move is marked when it lands on the opponent (`where the pursuer is`) or one pursuer move from it
    (`next to the pursuer` / `next to the evader`).
  - `--distances`: the state also gives `moves_to_each_exit`, the fewest moves each player needs to reach each
    exit from where it is, counting walls and the pursuer's diagonals (for example
    `"(0, 0)": {"you": 10, "opponent": 8}`).
  - The log's `prompt.version` is 2 from the change that made the pursuer's goal neutral ("The pursuer wants to
    stop it." instead of "…, by catching it or by guarding the exits."). Games logged without it used version 1.
    Version 3 adds, with `--distances` on the turns clock: "If you both reach an exit on the same turn, the evader
    is caught there."
- **Outcomes:**
  - **escaped:** the evader wins.
  - **caught:** the pursuer wins.
  - **held:** there was no escape before the limit, and the pursuer wins.

## The screen

- **Board:** P is the pursuer, E the evader, X an exit, and • marks recent moves.
- **Side panel:**
  - for each player: its last move, the probabilities it drew from, how many moves it has made, and its
    median latency
  - the **equilibrium for the current position**: V\*, whether either side must mix, and the minimax move
    probabilities
- **Title:** how often equilibrium play escapes from this start, out of 30 steps.

## Maps and starts

`9x9_top` (pillars, the default), `9x7_top` (the same, 9 wide and 7 tall, for shorter turn-based games)
and `11x11_top` (3x3 rooms with doors) all have exits only in the top-left
and top-right corners. The pursuer starts top-center and the evader bottom-center. From there a correct
pursuer always holds, so the evader escapes only through pursuer mistakes (see `../phase4/README.md`).
`--start random` starts the players anywhere at least 4 moves apart.

## The log (`results/games.jsonl`, one line per game)

Each line holds:
- the settings, the start, and the equilibrium's V\* and escape chance from that start
- the result and its time (or turn)
- per side: the number of moves, the median latency and the errors
- `decisions_log`: every decision with the position it was made from, the move, its latency, its
  probabilities (Jev, the LLM in probs mode, and the tables), and whether it was played. A real-time
  decision that finishes after the game has ended is not played.

`--no-save` skips logging.

## Files

- `view.py`: the CLI and the terminal view.
- `replay.py`: replays a logged game in the same view (no API). Turn-based games also show the solver's
  verdict on each move and the moves that gave up a won game. `--check` replays every game against its log.
- `exit_players.py`: the exit prompt, `JevExit`, `LLMExit`, `TableExit`, and the controls (reused from
  `real_time_demo`).
- `exit_engine.py`: `ExitMatch`, which adds escapes to the real-time demo's `Match`; `run_turns`; and
  `Recorded`, the decision logger. Real-time games use `real_time_demo`'s `run_live` unchanged.
- `test_view.py`: the prompt and exits, memory and hints, capture beating escape, turns minimax vs minimax matching the
  solver (400 games), a real-time game, and the LLM against a fake server.
