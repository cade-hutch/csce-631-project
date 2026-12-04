# Prompt ablation: telling the models their probabilities are a mixed strategy

The main result (phase 3) is negative: neither Jev's nor the LLM's probabilities shift toward mixing in
the states whose equilibrium requires it. The obvious alternative explanation is that neither model was
told its probabilities are *played*: Jev's probabilities are its confidence about which move is right, and
the LLM was only asked for "a probability for each available move". This ablation tests that.

```bash
conda activate 631
python run_ablation.py --no-query          # compare from the caches (free)
python run_ablation.py                     # query anything missing (5x5: 840 calls per model)
python run_ablation.py --maps 7x7_ring     # another map (2,520 calls per model)
```

## Design

- **One change.** v2 appends this paragraph to the instructions of both models (`FRAMING["v2"]` in
  `../phase2/agents.py`); the rules, map, positions, move descriptions, model versions and settings are
  identical to v1:

  > Your answer is used as a mixed strategy: your actual move this turn is drawn at random from the
  > probabilities you give. Your opponent knows your probabilities, but not which move will be drawn, and
  > chooses its own move to do as well as possible against them. Choose the probabilities that are best
  > for you against such an opponent.

  It states the minimax (security) objective, the setting in which an equilibrium strategy is optimal,
  without saying whether or how to randomize.
- **Outcome measures, fixed before looking at v2:** evader exploitability from the start; the top-move
  probability gap between pure-equilibrium and mixing-required states (minimax: ~0.3); one-step loss in
  each kind of state; pursuer capture rate vs the minimax evader.
- **Paired by state:** each change is v2 − v1 in the same state, with a stratified bootstrap CI over states
  (10,000 resamples, seed 0).
- **Noise floor:** the LLM answers differently each time it is asked, so the same comparison is run between
  two runs of the *same* v1 prompt (r1 → r2, from `../uncertainty/`). A v2 effect only counts if it is
  clearly larger than that.
- v1 answers: `../phase3/results/`. v2 answers: `results/<player>_<map>_v2.jsonl`, queried 2026-11-30 with
  `jev-1.14.0` and `gpt-5.4-mini-2026-03-17` (reasoning effort low, default sampling).

## Results

Full output: `results/run_log.txt` / `results/ablation_v2.json` (both maps, all runs). Intermediate logs:
`results/run_log_5x5_query.txt`, `results/run_log_7x7_query.txt`, `results/run_log_7x7_jev.txt`. Tables
and interpretation: `../NOTES.md` (section 7, "Prompt ablation").

Runs: 5x5 LLM v1 x3 (r1 from phase 3, r2-r3 from `../uncertainty/`), LLM v2 x2; 7x7 LLM v1 x2, LLM v2 x1;
Jev v1 and v2 on both maps (plus a 5x5 Jev v1 rerun). No missing answers. The OpenAI credits ran out
during the 7x7 v2 run; its last 2,150 answers and the 7x7 v1 rerun used `--service-tier flex` (same model
snapshot, half price, slower; each record notes its tier).

- **LLM: commits where there is one right move, on both maps, in both roles.** Single-move answers in
  pure-equilibrium states 84–94% (v1: 26–56%). Paired change in top-move probability there +0.09 to +0.13,
  vs at most ±0.02 between same-prompt runs. One-step loss in pure states falls on both maps.
- **LLM: never spreads more where mixing is required.** 5x5: no change beyond the same-prompt spread. 7x7:
  it commits there too (single-move answers 29–31% → 74% pursuer, 26–29% → 65% evader; top-move probability
  +0.09 / +0.06 vs noise ±0.01), away from the equilibrium.
- **Better pursuit, no more robust evasion.** Pursuer one-step loss in mixing-required states falls (5x5
  −25 to −30%, 7x7 −20%) and the 7x7 pursuer catches the minimax evader 73% of the time (v1 27–37%, minimax
  76%). Evader exploitability is unchanged (5x5 34–41% vs 35–43%; 7x7 32% vs 33–38%).
- **Jev: flattens evenly, on both maps.** Top-move probability −0.07 (5x5) / −0.05 (7x7) in pure and mixed
  states alike; Jev's own same-prompt noise is ±0.004. Gap unchanged; one-step loss in pure states +0.003
  on both maps; 7x7 evader exploitability 55% → 57%.
- **Confound:** v2 makes the LLM reason longer (output tokens 5x5 1.10–1.12M vs 0.67–0.69M; 7x7 3.45M vs
  2.27–2.39M). Jev's cost is unchanged.
- **Noise:** same-prompt LLM runs differ by up to ±0.09 in the 5x5 evader gap (with state-bootstrap CIs
  that exclude 0) but only ±0.01 on 7x7, so LLM effects are judged against the same-prompt spread.

## Reproducing

```bash
python run_ablation.py --no-query --maps 5x5_pillars 7x7_ring                  # the comparison, from the caches
python run_ablation.py --maps 5x5_pillars 7x7_ring --llm-runs 2                 # re-query anything missing
(cd ../uncertainty && python run_replicates.py --map 7x7_ring --replicates 2)   # 7x7 v1 rerun (noise floor)
```
