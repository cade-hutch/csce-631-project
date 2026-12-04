"""Run-to-run variance: ask every (state, role) again with identical settings, then compare the runs.

    python run_replicates.py                    # query LLM replicates 2 and 3 on 5x5_pillars (1,680 calls), evaluate
    python run_replicates.py --no-query         # evaluate from the caches only (free)
    python run_replicates.py --limit 2          # smoke test: query only the first 2 states per replicate
    python run_replicates.py --map 7x7_ring --replicates 2
    python run_replicates.py --player jev --replicates 2     # is Jev deterministic?

Replicate 1 is the original answers in ../phase3/results/. Replicates 2+ use the same model, reasoning
effort and prompt (v1); only the cache file differs (`llm-...-r2_<map>_v1.jsonl`, in ./results/).

Besides each replicate on its own, two combined policies show what "re-ask the LLM every turn" would
play, since each fresh answer is a new random draw:
  llm-avg   average of the replicates' probabilities (re-ask each turn, sample from the stated probabilities)
  llm-vote  share of replicates whose top move is each move (re-ask each turn, play the top move)
"""

import argparse
import asyncio
import itertools
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "phase2", ROOT / "phase3"):
    sys.path.insert(0, str(p))
from agents import JevPlayer, LLMPlayer, cache_key, cache_path, load_cache, policy_from_cache, query  # noqa: E402
from evaluate import ROLES, evaluate_map  # noqa: E402
from game import Game  # noqa: E402
from maps import MAPS, start_cells  # noqa: E402
from solver import requires_mixing, shapley  # noqa: E402

GAMMA, PURSUER_MOVES, HORIZON = 0.95, "8", 30  # same as phase 3

parser = argparse.ArgumentParser()
parser.add_argument("--map", choices=list(MAPS), default="5x5_pillars")
parser.add_argument("--player", choices=["llm", "jev"], default="llm")
parser.add_argument("--replicates", type=int, default=3, help="total, including the original")
parser.add_argument("--no-query", action="store_true")
parser.add_argument("--limit", type=int, help="query only the first N states (smoke test)")
parser.add_argument("--concurrency", type=int, help="default: 24 for the LLM, 8 for Jev (as in phase 3)")
parser.add_argument("--llm-model", default="gpt-5.4-mini")
parser.add_argument("--reasoning-effort", default="low")
parser.add_argument("--service-tier", choices=["flex"], help="OpenAI service tier for new LLM calls (flex = half price)")
args = parser.parse_args()

NAME = args.player
(HERE / "results").mkdir(exist_ok=True)
game = Game(MAPS[args.map], gamma=GAMMA, pursuer_moves=PURSUER_MOVES)
start = game.state_of(*start_cells(game))
V, X, Y, _ = shapley(game)
Q = game.q_values(V)
mixed = requires_mixing(V, Q)

# ------------------------------------------------------------------ query
caches, failed = [], 0
for r in range(1, args.replicates + 1):
    player = (LLMPlayer(args.llm_model, args.reasoning_effort, replicate=r, service_tier=args.service_tier)
              if args.player == "llm"
              else JevPlayer(replicate=r))
    path = cache_path(ROOT / "phase3" / "results" if r == 1 else HERE / "results", player, args.map)
    if r > 1 and not args.no_query:
        states = range(args.limit) if args.limit else None
        conc = args.concurrency or (24 if args.player == "llm" else 8)
        _, f = asyncio.run(query(player, game, ROLES, path, states=states, concurrency=conc))
        failed += f
    cache = load_cache(path)
    missing = sum(cache_key(game, k, role) not in cache for role in ROLES for k in range(len(game.states)))
    print(f"replicate {r}: {len(cache)} answers, {missing} missing ({path.name})")
    caches.append(cache)
if failed or any(cache_key(game, k, role) not in c for c in caches for role in ROLES for k in range(len(game.states))):
    sys.exit(f"{failed} calls failed this run; rerun to fill in the missing answers before evaluating")

# ------------------------------------------------------------------ policies
R = len(caches)
probs = {role: np.stack([policy_from_cache(game, c, role) for c in caches]) for role in ROLES}  # (R, S, A)
tops = {role: np.stack([policy_from_cache(game, c, role, argmax=True) for c in caches]) for role in ROLES}
policies = {}
for role in ROLES:
    policies[role] = {"minimax": X if role == "pursuer" else Y}
    for r in range(R):
        policies[role][f"{NAME}-r{r + 1}"] = probs[role][r]
    for r in range(R):
        policies[role][f"{NAME}-r{r + 1}-argmax"] = tops[role][r]
    policies[role][f"{NAME}-avg"] = probs[role].mean(0)
    policies[role][f"{NAME}-vote"] = tops[role].mean(0)
res = evaluate_map(game, V, X, Y, start, policies, HORIZON)

# ------------------------------------------------------------------ answer-to-answer agreement
agreement = {}
for role in ROLES:
    P, T = probs[role], tops[role] > 0
    pairs = list(itertools.combinations(range(R), 2))
    tv = np.mean([0.5 * np.abs(P[i] - P[j]).sum(1) for i, j in pairs], 0)  # per state
    same_top = np.all([(T[i] == T[0]).all(1) for i in range(R)], 0)
    agreement[role] = {}
    for label, mask in (("all", np.ones(len(game.states), bool)), ("pure", ~mixed[role]), ("mixed", mixed[role])):
        agreement[role][label] = {"n_states": int(mask.sum()), "same_top_move": float(same_top[mask].mean()),
                                  "mean_tv_distance": float(tv[mask].mean())}

# ------------------------------------------------------------------ tables
names = list(res["policies"])
reps = [f"{NAME}-r{r + 1}" for r in range(R)]
metrics = [
    ("evader exploitability (share)", "evader", "expl_share", "{:.0%}"),
    ("pursuer capture vs minimax", "pursuer", "capture_vs_minimax", "{:.0%}"),
    ("evader steps vs minimax", "evader", "steps_vs_minimax", "{:.1f}"),
    ("pursuer one-step loss", "pursuer", "loss_all", "{:.4f}"),
    ("evader one-step loss", "evader", "loss_all", "{:.4f}"),
    ("pursuer top prob, pure states", "pursuer", "top_prob_pure", "{:.3f}"),
    ("pursuer top prob, mixed states", "pursuer", "top_prob_mixed", "{:.3f}"),
    ("evader top prob, pure states", "evader", "top_prob_pure", "{:.3f}"),
    ("evader top prob, mixed states", "evader", "top_prob_mixed", "{:.3f}"),
]
get = lambda n, role, key: res["policies"][n][role][key]  # noqa: E731


def show(title, cols):
    print(f"\n{title}\n  {'':<32}" + "".join(f"{c:>12}" for c in cols) + f"{'mean':>10}{'sd':>10}")
    for label, role, key, fmt in metrics:
        vals = [get(n, role, key) for n in cols]
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"  {label:<32}" + "".join(f"{fmt.format(v):>12}" for v in vals)
              + f"{fmt.format(statistics.mean(vals)):>10}{fmt.format(sd):>10}")


print(f"\n== {args.map}: {len(game.states)} states, V*(start) = {V[start]:.3f}, "
      f"states requiring mixing: pursuer {mixed['pursuer'].sum()}, evader {mixed['evader'].sum()}")
show(f"{NAME} probabilities, each replicate", reps)
show(f"{NAME} top move only, each replicate", [f"{n}-argmax" for n in reps])
combined = (f"{NAME}-avg", f"{NAME}-vote", "minimax")
print("\nRe-asking every turn (combined replicates)\n  " + f"{'':<32}" + "".join(f"{n:>12}" for n in combined))
for label, role, key, fmt in metrics:
    print(f"  {label:<32}" + "".join(f"{fmt.format(get(n, role, key)):>12}" for n in combined))
print("\nAgreement between replicates (same top move in all; mean pairwise total-variation distance)")
for role in ROLES:
    for label, a in agreement[role].items():
        print(f"  {role:<8} {label:<6} n={a['n_states']:<4} same top move {a['same_top_move']:.0%}"
              f"   TV distance {a['mean_tv_distance']:.3f}")

calls = {}
for r, c in enumerate(caches, 1):
    recs = list(c.values())
    calls[f"r{r}"] = {"n": len(recs), "models": sorted({x["model"] for x in recs}),
                      "median_latency_s": statistics.median(x["latency_s"] for x in recs),
                      "total_input_tokens": sum(x["input_tokens"] for x in recs),
                      "total_output_tokens": sum(x["output_tokens"] for x in recs),
                      "raw_sum_off": sum(abs(x.get("raw_sum", 1) - 1) > 0.01 for x in recs),
                      "identical_to_r1": (sum(x["probabilities"] == caches[0][x["key"]]["probabilities"] for x in recs)
                                          if r > 1 else None)}
print("\nCalls")
for r, c in calls.items():
    print(f"  {r}: n={c['n']}  {', '.join(c['models'])}  median {c['median_latency_s']:.2f} s  "
          f"tokens in/out {c['total_input_tokens']:,} / {c['total_output_tokens']:,}  sums off by >0.01: {c['raw_sum_off']}"
          + (f"  answers identical to r1: {c['identical_to_r1']}/{c['n']}" if c["identical_to_r1"] is not None else ""))

out = HERE / "results" / (f"replicates_{args.map}.json" if NAME == "llm" else f"replicates_{NAME}_{args.map}.json")
out.write_text(json.dumps({"map": args.map, "player": NAME, "replicates": R, "metrics": res["policies"], "agreement": agreement,
                           "calls": calls}, indent=2, default=float))
print(f"\nsaved {out.relative_to(HERE)}")
