# Phase 2: Jev and an LLM on the 5x5 map

Each player answers one question per (state, role): 420 states x 2 roles = 840 calls per player.
Its probabilities in each state are its mixed strategy, scored with the phase-1 solver
(`../game.py`, `../solver.py`).

```bash
conda activate 631                      # numpy, scipy, typesafe-sdk 0.7.2, openai, python-dotenv
python run_agents.py                    # query anything not cached, then evaluate
python run_agents.py --no-query         # evaluate from the caches only (free, ~5 s)
python run_agents.py --players jev      # one player; also --llm-model, --reasoning-effort, --jev-model
```

- `.env` holds `TYPESAFE_API_KEY` and `OPENAI_API_KEY`.
- `agents.py`: the prompt, `JevPlayer`, `LLMPlayer`, querying with a JSONL cache, answers to policy arrays.
- `run_agents.py`: exploitability, per-state comparison with minimax, capture matchups, cost.
- `results/<player>_5x5_pillars_v1.jsonl`: every answer (`v1` = `PROMPT_VERSION`; bump it when the
  prompt changes). `results/agents_5x5_pillars.json`: the summary. `results/run_log.txt`: the last full run.

## Setup

- **Jev**: `jev-1.14.0`, one `Choice` question; its probabilities are the policy.
- **LLM**: `gpt-5.4-mini`, reasoning effort low (the same model as the maze race), Responses API with a
  strict JSON schema with one probability per legal move. Probabilities are clipped at 0 and normalized.
- **Same information for both**: the rules (simultaneous moves, who moves how, capture rule, goals),
  the map with `P`/`E` marked, both positions, and one option per legal move described only by where it
  lands (`"Move down-left to (4, 3)."`). There are no hints about good moves. The LLM is additionally
  told "Give a probability for each available move. The probabilities must sum to 1." Neither model
  is told that its probabilities are played as a mixed strategy (a candidate ablation).
- `<name>-argmax` always plays the top choice, to test whether the probabilities themselves help.

## Results

Exploitability from the start state, as a share of the worst possible (0% = equilibrium):

| | minimax | Jev | LLM | greedy | random |
|---|---|---|---|---|---|
| pursuer | 0% | 100% | 100% | 100% | 99% |
| evader | 0% | 49% | 38% | 30% | 51% |

Head-to-head against the minimax opponent (30-step episodes):

| | Jev | LLM | greedy | minimax |
|---|---|---|---|---|
| as pursuer: capture rate vs minimax evader | 18% | 96% | 98% | 98% |
| as evader: steps until caught by minimax pursuer | 6.9 | 10.7 | 10.3 | 11.7 |

Per state (one-step loss = how much worse than V\*(s) the state's strategy does against the worst
reply; it doesn't depend on which equilibrium you compare to):

| | one-step loss, pure-eq states | one-step loss, mixed-eq states | top-move probability (pure / mixed) | pure answers (pure / mixed) |
|---|---|---|---|---|
| Jev pursuer | 0.026 | 0.047 | 0.58 / 0.53 | 0% / 0% |
| LLM pursuer | 0.008 | 0.044 | 0.86 / 0.82 | 50% / 50% |
| Jev evader | 0.039 | 0.054 | 0.46 / 0.46 | 0% / 0% |
| LLM evader | 0.008 | 0.026 | 0.81 / 0.75 | 41% / 47% |
| minimax pursuer | 0 | 0 | 1.00 / 0.70 | 100% / 9% |
| minimax evader | 0 | 0 | 1.00 / 0.64 | 100% / 0% |

Cost (latency under 16 concurrent requests):

| | median latency | tokens per call (in / out) |
|---|---|---|
| Jev | 0.12 s | 649 / 46 |
| LLM | 5.55 s | 403 / 822 (mostly reasoning) |

### Takeaways

1. **The LLM plays much better than Jev.** As pursuer it catches the minimax evader 96% of the time
   (Jev 18%). As evader it is less exploitable (38% vs 49%) and survives longer. In states with a
   single correct move, its one-step loss is about 3–5x lower than Jev's.
2. **Neither model randomizes where it should.** Jev spreads its probability about equally in every
   state. The LLM gives a single move about half the time, whether or not the equilibrium is mixed.
   Both lose the most in mixed-equilibrium states, and there the pursuer gap almost disappears
   (0.044 vs 0.047).
3. **Probabilities help a little** over always playing the top choice (evader: Jev 49% vs 53%,
   LLM 38% vs 43%).
4. **Jev is about 46x faster** (0.12 s vs 5.6 s per decision).
5. **Pursuer exploitability saturates.** Every non-equilibrium pursuer scores about 100%: if the
   pursuer slips anywhere, a best-responding evader can loop forever. That is real, but it doesn't
   separate pursuers. For the pursuer, one-step loss and capture against minimax are the
   informative numbers.

## Next

- Prompt ablation for both models, e.g. telling them their probabilities are played as a mixed
  strategy, or adding distances.
- 6x6 / 7x7 maps.
