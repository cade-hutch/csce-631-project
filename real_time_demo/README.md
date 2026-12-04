# Real-time demo: speed vs. decision quality

The study plays turns: both players move at once, so a model's speed never matters. Here there
are **no turns**. Each player moves the moment its answer comes back, then immediately decides
again, so a faster model moves more often. It decides from the position it saw when it *started*
thinking, so a slow model's moves are based on stale information.

Same maps, same moves (pursuer 9, evader 5), capture = both on the same cell. A game ends at
capture or at the time limit (default 60 s).

```bash
conda activate 631
python rt_demo.py live  --pursuer jev --evader minimax                   # live API, terminal view
python rt_demo.py sim   --pursuer jev-cached --evader llm-cached           # 500 offline games (free)
python rt_demo.py sim   --pursuer jev-cached --evader llm-cached --sweep evader=0.12,0.5,2,5
python rt_demo.py sim   --pursuer llm-cached --evader jev-cached --watch   # play one simulated game back
python rt_demo.py probe --jev --llm-provider groq --models <model> <model> # time models on the game prompt
python test_rt.py                                                          # offline checks
```

Common options: `--map`, `--time-limit`, `--games`, `--random-start`, `--seed`, `--latency ROLE=SEC`
(fixed latency for a table player), `--local-latency` (think time for minimax/greedy/random, default
0.12 s = Jev's median). LLM options: `--llm-provider` (openai, groq, cerebras, gemini), `--llm-model`,
`--llm-base-url`, `--max-tokens`, `--reasoning-effort`.

## Players

| name | what it is | speed |
|---|---|---|
| `jev` | TypeSafe Jev, live API; samples its move from Jev's probabilities | live (~0.09 s median) |
| `llm` | any OpenAI-compatible chat model, live; asked to reply with one move name | live |
| `jev-cached`, `llm-cached` | the study's saved answers (`gpt-5.4-mini` for the LLM) | latencies drawn from the study's recordings |
| `minimax`, `greedy`, `random` | policy tables, no API | fixed, `--local-latency` |

Add `-argmax` to a cached player to always play its top choice. Table players also work in `live`
mode (they wait their latency, then move). Live players get a real-time version of the prompt (it says
there are no turns and the opponent may move while you think); the cached answers used the turn-based prompt.

## Using the fastest LLM

OpenAI models, one call at a time on the game prompt (`probe`, 15 calls each):

| backend | median | p90 |
|---|---|---|
| Jev | 0.09 s | 0.12 s |
| gpt-4o-mini | 0.50 s | 0.55 s |
| gpt-4.1-mini | 0.52 s | 0.77 s |
| gpt-5.4-nano, `--reasoning-effort none` | 0.52 s | 0.77 s |
| gpt-5-nano, `--reasoning-effort minimal` | 0.53 s | 0.66 s |
| gpt-5.4-mini, `--reasoning-effort none` | 0.66 s | 0.98 s |
| gpt-5-mini, `--reasoning-effort minimal` | 0.68 s | 0.74 s |
| gpt-5.4-mini, `--reasoning-effort low` (the study's setting) | 3.38 s | 6.94 s |

All 16 chat models on the account were also timed (8 calls each, lowest reasoning setting): gpt-4.1 0.52 s,
gpt-5.4-nano 0.59 s, gpt-4o 0.60 s, gpt-4o-mini 0.65 s; the newer gpt-5.5/5.6/6.x models are 0.7–1.3 s.
So ~0.5 s is the floor for OpenAI chat models. `gpt-live-1`/`1.1` aren't chat models (untested).

The fastest OpenAI models are ~0.5 s, still ~5–6x slower than Jev. Groq or Cerebras might be faster:
put `GROQ_API_KEY` / `CEREBRAS_API_KEY` in `.env` (see `.env.example`), take model names from the
provider's list, and run `python rt_demo.py probe --jev --llm-provider groq --models <a> <b>`.

```bash
python rt_demo.py live --pursuer jev --evader llm --llm-model gpt-5.4-nano --reasoning-effort none
python rt_demo.py live --pursuer llm --evader jev --llm-model gpt-5.4-nano --reasoning-effort none --games 3
```

Before the clock starts, each API player makes one throwaway decision so opening the connection isn't
charged to its first move (without this the LLM's first move took ~1 s). Connections stay open
across `--games`. The LLM is asked for one move name, the fastest way to get a move out of it. A reply
that doesn't name a legal move counts as "stay" and shows up as an error in the panel.

Live results, Jev vs `gpt-5.4-nano` (reasoning none), 5x5, 3 games each:
- Jev pursuer: caught the LLM at 0.5–0.6 s every time. **The LLM never completed a move.**
- LLM pursuer: caught Jev at 2.7–3.0 s every time (5–6 LLM moves vs 25–30 Jev moves).

## Map-size sweep: can a slower, smarter evader survive on a bigger map?

`size_sweep.py` plays live games, Jev (pursuer) vs an LLM (evader, default `gpt-5.4-nano`, reasoning
none), on the 5x5_pillars pattern scaled up (`--size N` in `rt_demo.py` shows one). Big maps use
`maps_rt.LiteGame`, which never enumerates states, so no solver and no tables. Games are played one at a
time and each is saved, so `--games 10` only plays the missing ones.

```bash
python size_sweep.py                       # sizes 5 9 13 17 21, 3 games each, 60 s
python size_sweep.py --games 10            # top up
python size_sweep.py --report              # table only
python rt_demo.py live --size 21 --pursuer jev --evader llm --llm-model gpt-5.4-nano --reasoning-effort none
```

Pilot (3 games per size, 60 s limit):

| map | LLM survived | median capture | Jev moves | LLM moves | latency Jev / LLM |
|---|---|---|---|---|---|
| 5x5 | 0/3 | 0.5 s | 6 | 0.7 | 0.10 s / 0.50 s |
| 9x9 | 0/3 | 0.9 s | 9 | 1.0 | 0.09 s / 0.64 s |
| 13x13 | 0/3 | 1.5 s | 16 | 2.3 | 0.09 s / 0.59 s |
| 17x17 | 0/3 | 2.2 s | 24 | 3.3 | 0.09 s / 0.67 s |
| 21x21 | 0/3 | 2.8 s | 37 | 6.3 | 0.09 s / 0.55 s |

- **Size alone doesn't give the LLM a chance.** Capture time grows linearly, about 0.15 s per row. At
  that rate the LLM would need a map about 400 wide to last 60 s.
- **Jev chases efficiently on open maps.** It crosses an NxN map in about N moves, nearly a straight line.
  The LLM moves once per 5–7 Jev moves, so even perfect evasion can't outrun it.
- Nano (reasoning off) sometimes just stays in its corner at the start.

### Structured maps (same structure at every size)

`--layout rooms`: 3x3 rooms with a door in every shared wall. `--layout maze`: a braided maze (25% of
walls removed for loops), one fixed maze per size. `--layout mazes`: a different maze for each game
number (game g = maze g for every evader). Pilot, 3 games per size, 60 s:

| map | rooms: LLM survived / median end | maze: LLM survived / median end |
|---|---|---|
| 7x7 | 0/3 / 1.0 s | 0/3 / 1.4 s |
| 11x11 | 0/3 / 1.5 s | **3/3 / 60 s** |
| 15x15 | 0/3 / 2.6 s | 0/3 / 3.7 s |
| 19x19 | 0/3 / 2.7 s | 0/3 / 11.3 s |
| 23x23 | 0/3 / 4.1 s | 1/3 / 7.5 s |

- **Rooms behave like open maps.** Jev routes through the doors easily.
- **Mazes don't follow size; they depend on the particular maze.** On the 11x11 maze, Jev can't catch
  **even an evader that never moves** (`--evader still`, 30 s, 297 Jev moves), and a random evader
  survives too. So the LLM surviving there shows Jev getting lost, the same looping as in the
  maze race, not the LLM evading well.
- To measure what the LLM's decisions add: run `--layout mazes` (several mazes per size) for the LLM and
  for the `still` / `wander` controls at the LLM's speed, and compare survival.

```bash
python size_sweep.py --layout mazes --games 4 --time-limit 30                  # LLM
python size_sweep.py --layout mazes --games 4 --time-limit 30 --evader still   # controls, same mazes
python size_sweep.py --layout mazes --games 4 --time-limit 30 --evader wander
python rt_demo.py live --size 11 --layout maze --pursuer jev --evader still --latency evader=0.52
```

### Controlled maze run: does the LLM's evasion beat no intelligence?

`--layout mazes`, 4 different mazes per size (game g = maze g for every evader), 30 s limit. The LLM
(`gpt-5.4-nano`, reasoning none) against two controls at its speed (0.52 s per move): `still` never moves,
`wander` moves randomly. `python compare_sweeps.py --layout mazes --time-limit 30` prints this, plus a
maze-by-maze table (saved in `results/compare_mazes_30s.txt`).

| map | LLM survived | still survived | wander survived |
|---|---|---|---|
| 7x7 | 0/4 | 0/4 | 0/4 |
| 11x11 | 1/4 | 1/4 | 1/4 |
| 15x15 | 2/4 | 1/4 | 1/4 |
| 19x19 | 2/4 | 2/4 | 2/4 |
| 23x23 | 2/4 | 2/4 | 3/4 |
| **total** | **7/20** | **6/20** | **7/20** |

- **Bigger mazes do let a slow evader survive**: 0% at 7x7, about 50% from 15x15 up (30 s limit).
- **But the LLM does no better than an evader that never moves or one that moves randomly.** Survival
  comes from Jev getting lost in bigger mazes, not from the evader's decisions.
- Maze by maze it's noisy: the LLM survives some mazes the controls don't and vice versa. With one game
  per maze per evader, that's within chance (Jev's own moves are random draws).
- So for this fast LLM (no reasoning), the "smarter" premise doesn't show up: its decisions add nothing
  measurable over standing still.

## Results so far (offline, from the saved answers)

Checks: with equal fixed latencies the real-time game is exactly the turn-based game. Minimax vs
minimax: 98% caught (exact: 97.8%). Jev vs LLM: 20% (study: 20.5%).

Jev pursuer vs LLM evader, varying the LLM's latency (Jev at its recorded ~0.12 s; 500 games, 60 s):

| LLM latency | 0.12 s | 0.25 s | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|---|---|
| 5x5: caught | 82% | 98% | 100% | 100% | 100% | 100% |
| 6x6: caught | 58% | 91% | 97% | 100% | 100% | 100% |

LLM pursuer vs Jev evader, varying the LLM's latency:

| LLM latency | 0.12 s | 0.25 s | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|---|---|
| 5x5: caught / median time | 100% / 0.6 s | 100% / 1.2 s | 100% / 2.7 s | 100% / 6.0 s | 99% / 11.5 s | 94% / 22 s |
| 6x6: caught / median time | 100% / 0.9 s | 100% / 1.9 s | 100% / 4.0 s | 100% / 7.9 s | 100% / 14 s | 86% / 30 s |

Evaders at Jev's speed (0.12 s) vs the slow LLM pursuer (recorded ~5.5 s), 5x5:

| evader | jev-cached | greedy | minimax | random |
|---|---|---|---|---|
| caught within 60 s | 93% | **0%** | 12% | 100% |

Takeaways:
1. **As pursuer, Jev's speed wins.** A slow LLM evader barely moves before Jev reaches it (under
   1 s). The LLM needs to be about as fast as Jev (~0.12 s) to escape at all.
2. **As evader, Jev's speed doesn't save it.** The LLM pursuer still wins at 5 s per move. When the
   pursuer is next to it, Jev's evader steps onto the pursuer with probability 0.16. Making ~40 moves per
   LLM decision, it soon does.
3. **Speed is decisive only with sensible moves.** A greedy evader at Jev's speed is *never* caught by
   the slow LLM, while Jev at the same speed is caught 93% of the time.

Caveats: the LLM's recorded latency (~5.5 s) was measured with 16–24 requests in flight. A single call
at a time is probably faster (~1.3 s in the maze race), so use `probe`. The cached answers come from the
turn-based prompt, and minimax is the turn-based equilibrium, not a real-time one.

## Files

- `rt_engine.py`: rules, the live runner (wall clock) and the offline event simulator.
- `rt_players.py`: real-time prompt, `JevLive`, `ChatLLMLive` (OpenAI-compatible), table players.
- `rt_demo.py`: CLI (`live`, `sim`, `probe`) and the terminal view (the board comes from `../viewer/replay.py`).
- `maps_rt.py`: pillar maps of any size and `LiteGame` (no state tables).
- `size_sweep.py`: the map-size sweep.
- `compare_sweeps.py`: the LLM vs the `still`/`wander` controls on the same maps.
- `test_rt.py`: move parsing, the LLM backend against a fake server, and the turn-based check.
