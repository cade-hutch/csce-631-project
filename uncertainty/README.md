# Uncertainty: replicates and bootstrap

How much do the phase-3 numbers depend on chance? Two separate sources:

1. **The LLM's answer-to-answer randomness.** Phase 3 has one answer per (state, role). `run_replicates.py`
   asks every 5x5 question twice more with identical settings and compares the three runs.
2. **Which states happen to be in the map.** `state_bootstrap.py` puts 95% confidence intervals on
   per-state summaries (top-move probability gap between pure and mixing-required states, one-step loss
   differences between players), with no API calls.

The metrics themselves are exact (no Monte Carlo), so these are the only sources of uncertainty.

```bash
conda activate 631
python state_bootstrap.py                 # free, ~1 min, all maps
python run_replicates.py --no-query       # free, from the cached replicates
python run_replicates.py                  # re-query anything missing (5x5: 1,680 calls for replicates 2-3)
python run_replicates.py --player jev --replicates 2      # Jev rerun (840 calls, ~12 s)
python run_replicates.py --map 7x7_ring --replicates 2 --service-tier flex   # 7x7 LLM rerun (2,520 calls)
```

- Replicate 1 is the original `../phase3/results/llm-gpt-5.4-mini-low_5x5_pillars_v1.jsonl`. Replicates 2 and
  3 are `results/llm-gpt-5.4-mini-low-r{2,3}_5x5_pillars_v1.jsonl`: same model snapshot
  (`gpt-5.4-mini-2026-03-17`), reasoning effort low, default sampling, prompt v1. Queried 2026-11-30.
- `llm-avg` (mean of the replicates' probabilities) and `llm-vote` (share of replicates whose top move is
  each move) are what an LLM re-asked every turn would play: each fresh answer is a new random draw, so
  re-asking is itself a source of mixing.
- Bootstrap: 10,000 resamples, seed 0, stratified by pure / mixing-required states; permutation test with
  10,000 shuffles. States aren't fully independent (neighboring positions are similar), so read the
  intervals as "how much the summary depends on the particular states", not as sampling error.
- "Requires mixing" = no single move guarantees V\*(s) (`solver.requires_mixing`), independent of which
  equilibrium the LP returns.

## Results

Full output: `results/state_bootstrap_log.txt`, `results/run_log.txt` (JSON next to them). Tables and
interpretation are in `../NOTES.md` (section 7).

- **Bootstrap:** both pursuers put less weight on their top move where mixing is required (p <= .02 on
  every map), but only 10–27% as much as minimax does; Jev's evader doesn't shift. Greedy's one-step loss
  beats the LLM's in 5 of 6 map/role pairs (tied on the 5x5 pursuer); the LLM beats Jev in all 6.
- **Replicates (5x5):** single-run metrics are stable (pursuer capture 96% in all three, one-step loss sd
  0.0003); evader exploitability varies most (35–43%). The pursuer's answers disagree more across runs in
  mixing-required states (same top move 60% vs 86%, Fisher p = 3e-6); the evader's don't (p = 0.21).
  Averaging the runs (`llm-avg`) cuts evader exploitability to 30%.
- **7x7 (2 runs, `--map 7x7_ring --replicates 2`):** per-state averages are much steadier than on 5x5
  (top-prob gap +0.080 vs +0.074), but the capture rate vs the minimax evader is fragile: 37% vs 27%, and
  75% vs 38% playing the top move only. The pursuer's answers again disagree more in mixing-required states
  (same top move 69% vs 86%, Fisher p = 3e-6; evader 71% vs 77%, p = 0.17). Averaging the runs gives evader
  exploitability 34% (single runs 33–38%), so the 5x5 averaging benefit doesn't clearly carry over. The
  rerun used `--service-tier flex` (same model snapshot; latencies not comparable).
- **Jev (5x5 rerun, `--player jev --replicates 2`):** nearly deterministic. Only 23/840 answers are
  bit-identical, but the mean total-variation distance between runs is 0.04 (LLM 0.18–0.25), the top move
  agrees in 88–93% of states, and every metric matches within 0.003 (`results/run_log_jev.txt`).
- **Cost:** 1,680 calls (r2 + r3), 677k input / 1.35M output tokens, ~3.5 min per replicate at 24
  concurrent requests, 0 failures; 1 answer of 2,520 didn't sum to 1 and was normalized.
