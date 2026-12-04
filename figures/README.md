# Figures

Every figure in the report, made from the saved results. No API calls.

```bash
conda activate 631                     # numpy, scipy, matplotlib 3.11
python make_figures.py                 # all figures, ~30 s
python make_figures.py --only 3 4 A2   # some of them
```

- `main/` holds figures 1–6, `appendix/` holds A1–A5, each as `.png` (300 dpi, for Google Docs or slides) and `.pdf` (vector).
- **Compact variants** for the report's page limit (`--only 1c 5c`):
  - `fig1_game_compact` keeps the maps and the guessing game.
  - `fig5_prompt_ablation_compact` keeps the single-move panels.
  - The full versions remain for slides and the appendix.
- **Report numbering** (`../report/report.docx`) follows order of appearance, so it differs from the file names:

  | Report | File |
  |---|---|
  | Figure 1 | `fig1_game_compact` |
  | Figure 2 | `fig3_headtohead_exploitability` |
  | Figure 3 | `fig4_randomize_where_needed` |
  | Figure 4 | `fig5_prompt_ablation_compact` |
  | Figure 5 | `fig7_supplementary` |
  | A1 | `fig2_where_mixing` |
  | A2 | `figA1_bound` |
  | A3 | `figA2_one_step_loss` |
  | A4 | `figA3_gap_ci` |
  | A5 | `fig5_prompt_ablation` |
  | A6 | `figA5_jev_ablation` |
  | A7 | `figA4_cost` |
  | A8 | `fig6_run_to_run` |
- `make_figures.py` has one function per figure. `data.py` loads results and solved games. `style.py` sets the palette, fonts and mark helpers.
- Inputs:
  - `../phase3/results/summary.json` and the answer caches in `../phase3/results/`
  - `../uncertainty/results/` (reruns and the state bootstrap)
  - `../ablation/results/ablation_v2.json`
  - games re-solved with `../solver.py`
- Sized for a 6.5 in text width, in Arial 6.5–8.5 pt to match the report body.
- Colors follow the player in every figure: LLM blue, Jev orange, greedy aqua, minimax dark gray (the reference), random light gray (context). The three hues passed the colorblind-safety check for all pairs. Every series is also named in a legend or label, because orange and aqua are low-contrast on white.
- Prompt v1 vs v2 is always hollow vs filled in the model's own color, so it also reads in grayscale.

## Draft captions

**Figure 1 (`fig1_game`). The game.**
- (a) The three maps. Walls are dark; the pursuer (P) starts top-left, the evader (E) bottom-right.
- Both players move at the same time. The pursuer has 9 moves (stay, 4 directions, 4 diagonals) and the evader 5. Capture happens when they land on the same cell or swap cells.
- (b) A state that requires mixing: the pursuer is directly above the cornered evader. Each side must guess the other's move. No single move guarantees the value (V\* = 0.84), and the equilibrium is 50/50 for both players.
- (c, d) When the pursuer moves like the evader, the evader is never caught (V\* = 0) and no state requires mixing. Giving the pursuer diagonal moves makes 12–16% of states require mixing. γ = 0.95.

**Figure 2 (`fig2_where_mixing`). Where the equilibrium mixes.**
- (a) V\* for every pursuer cell, with the evader fixed at its start cell (E). Darker means capture comes sooner.
- Rings mark states where no single move guarantees the value for at least one player.
- (b) Share of states that require mixing, by how many pursuer moves separate the players. The number of states is under each bar; faded bars have fewer than 20 states.
- Mixing is concentrated in adjacent positions (38–52%) and in a few symmetric long-range positions, such as the corner-to-corner start.

**Figure 3 (`fig3_headtohead_exploitability`). Head-to-head and exploitability.**
- (a) Probability that each pursuer catches the minimax evader within 30 steps.
- (b) Evader exploitability from the start: what a best-responding pursuer gains over V\*, as a share of the worst case (1 − V\*).
- Bars are the mean over runs of the same prompt; dots are individual runs. The LLM has 3 runs on 5x5, 2 on 7x7 and 1 on 6x6; Jev has 2 runs on 5x5.
- Values are computed exactly, with no sampling.
- Pursuer exploitability isn't shown: every non-equilibrium pursuer is 99–100% exploitable.

**Figure 4 (`fig4_randomize_where_needed`). Do the models randomize where the equilibrium does?**
- Mean probability on the most likely move, in states with a pure equilibrium vs states that require mixing, for the pursuer (a) and the evader (b).
- Minimax drops by 0.26–0.36. The LLM drops by at most 0.08, Jev by at most 0.05, and Jev's evader not at all.
- Data is the first run of the neutral prompt. Confidence intervals and the other runs are in Fig. A3.

**Figure 5 (`fig5_prompt_ablation`). Prompt ablation for the LLM.**
- v2 adds one paragraph telling the model its probabilities are played as a mixed strategy against an opponent who knows them.
- (a, b) Share of states in which the LLM puts ≥99% on one move.
  - Hollow dots: neutral prompt v1 (3 runs on 5x5, 2 on 7x7). Filled dots: v2 (2 runs on 5x5, 1 on 7x7).
  - Arrows show the mean change; bars show minimax.
- Under v2 the LLM commits far more in pure-equilibrium states. On 7x7 it also commits in states that require mixing, which moves away from the equilibrium.
- (c, d) Outcomes. Evader exploitability doesn't change. On 7x7 the pursuer catches the minimax evader far more often (27–37% → 73%).

**Figure 6 (`fig6_run_to_run`). The LLM's run-to-run randomness.**
- Share of states whose top move is the same in every run of the same (neutral) prompt, split by whether the equilibrium is pure or requires mixing.
- The pursuer's answers vary most exactly where mixing is required (Fisher's exact test, p = 3×10⁻⁶ on both maps). The evader's don't.
- 5x5 has 3 runs and 7x7 has 2, so the 5x5 bars face a stricter test.

**Figure 7 (`fig7_supplementary`). Supplementary experiments (report Section 5).**
- (a) Median time per move: Jev, and gpt-5.4-nano and gpt-5.4-mini at reasoning effort none or low. Values from
  `../real_time_demo/README.md` (15 calls each, one at a time), except nano at low, the median over the quiz answers.
- (b) The 9x7 exit map with the pursuer on the left exit and the evader at (4, 4): only `right` keeps the hold.
- (c, d) The exit-game quiz (`../phase4/quiz.py`, saved answers in `../phase4/results/quiz/`): share of the 40
  positions per role where the move played was safe, with 95% Wilson intervals, and a random legal move.

**Figure A1 (`figA1_bound`). One-step loss bounds exploitability.**
- Each point is one state of one map: exploitability from that state, plotted against the discounted sum of one-step losses along the play of the policy against its best response.
- Rows: (a) pursuer policies, (b) evader policies.
- Every point lies on or below the diagonal. `../phase3/check_bound.py` confirms the bound numerically to 6×10⁻¹⁰.

**Figure A2 (`figA2_one_step_loss`). Mean one-step loss per state (0 = equilibrium).**
- 95% bootstrap confidence intervals over states (10,000 resamples).
- On every map and in both roles, greedy is better than or tied with the LLM, the LLM is better than Jev, and Jev is better than random. Greedy and the LLM tie on the 5x5 pursuer.

**Figure A3 (`figA3_gap_ci`). Gap in mean top-move probability, pure-equilibrium minus mixing-required states.**
- 95% stratified bootstrap confidence intervals over states. Hollow dots are the LLM's other runs of the same prompt.
- Minimax's gap is 0.26–0.36; the models' gaps are 0–0.11.
- The pursuers' small gaps hold across runs; the LLM evader's 5x5 gap does not.

**Figure A4 (`figA4_cost`). Cost per decision.**
- (a) Median latency on 5x5, on OpenAI's standard tier with 8–24 requests in flight. The 7x7 v2 run and the 7x7 rerun used the slower flex tier and are left out.
- (b) Output tokens per decision. For the LLM these are mostly reasoning tokens.
- v2 makes the LLM reason about 45–60% longer; Jev's cost doesn't change.

**Figure A5 (`figA5_jev_ablation`). Prompt ablation for Jev.**
- Mean top-move probability in pure vs mixing-required states, v1 (hollow) vs v2 (filled).
- v2 lowers both by the same amount, so the gap doesn't change. Jev's probabilities respond to the wording, but not strategically.
