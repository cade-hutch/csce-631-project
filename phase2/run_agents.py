"""Phase 2: score Jev and the LLM on the 5x5 map against the exact equilibrium.

    python run_agents.py                  # query whatever isn't cached (Jev ~15 s, LLM ~10 min), then evaluate
    python run_agents.py --no-query       # evaluate from the caches only (free)
    python run_agents.py --players jev    # just one player

Each player's probabilities in each state are its mixed strategy ("jev", "llm"); "<name>-argmax"
always plays its top choice, to see whether the probabilities themselves help.
"""

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agents import (  # noqa: E402
    PROMPT_VERSION, JevPlayer, LLMPlayer, cache_key, cache_path, load_cache, policy_from_cache, query)
from game import MAPS, Game, greedy_policy, random_policy  # noqa: E402
from solver import capture_stats, exploitability, shapley  # noqa: E402

MAP = "5x5_pillars"
GAMMA = 0.95
PURSUER_MOVES = "8"
HORIZON = 30
START = ((0, 0), (4, 4))
ROLES = ("pursuer", "evader")
RESULTS = HERE / "results"

parser = argparse.ArgumentParser()
parser.add_argument("--players", nargs="+", choices=["jev", "llm"], default=["jev", "llm"])
parser.add_argument("--no-query", action="store_true", help="don't call any API; use cached answers only")
parser.add_argument("--concurrency", type=int, default=16)
parser.add_argument("--jev-model", default=None, help="default: the API's default (jev-latest)")
parser.add_argument("--llm-model", default="gpt-5.4-mini")
parser.add_argument("--reasoning-effort", default="low", help="'none' for a non-reasoning model")
args = parser.parse_args()

players = {"jev": JevPlayer(args.jev_model),
           "llm": LLMPlayer(args.llm_model, None if args.reasoning_effort == "none" else args.reasoning_effort)}
players = {name: players[name] for name in args.players}

game = Game(MAPS[MAP], gamma=GAMMA, pursuer_moves=PURSUER_MOVES)
start = game.state_of(*START)
V, X, Y, _ = shapley(game)
Q = game.q_values(V)
max_expl = {"pursuer": V[start], "evader": 1 - V[start]}  # worst case: BR value 0 (pursuer) or 1 (evader)

RESULTS.mkdir(exist_ok=True)
caches = {}
for name, player in players.items():
    path = cache_path(RESULTS, player, MAP)
    if not args.no_query:
        _, failures = asyncio.run(query(player, game, ROLES, path, concurrency=args.concurrency))
        if failures:
            sys.exit(f"{failures} {name} calls failed; rerun to fill them in (answers so far are cached)")
    caches[name] = load_cache(path)
    missing = sum(cache_key(game, k, r) not in caches[name] for r in ROLES for k in range(len(game.states)))
    if missing:
        sys.exit(f"{missing} {name} answers missing from {path.name}; run without --no-query")

policies = {}
for role in ROLES:
    policies[role] = {"minimax": X if role == "pursuer" else Y}
    for name in players:
        policies[role][name] = policy_from_cache(game, caches[name], role)
        policies[role][f"{name}-argmax"] = policy_from_cache(game, caches[name], role, argmax=True)
    policies[role]["greedy"] = greedy_policy(game, role)
    policies[role]["random"] = random_policy(game, role)
print(f"map {MAP}, {len(game.states)} states, V*(start) = {V[start]:.4f}")
results = {"map": MAP, "gamma": GAMMA, "horizon": HORIZON, "prompt_version": PROMPT_VERSION,
           "players": {n: p.cache_tag for n, p in players.items()}, "value_start": V[start],
           "exploitability": {}, "per_state": {}, "matchups": {}, "calls": {}}

# ------------------------------------------------------------------ exploitability
print("\nExploitability (0 = equilibrium; '% of max' = share of the worst possible from the start state)")
print(f"  {'policy':<24}{'from start':>11}{'% of max':>10}{'mean':>9}{'max':>9}")
for role in ROLES:
    for name, pi in policies[role].items():
        e = np.round(exploitability(game, V, pi, role), 6) + 0.0
        share = e[start] / max_expl[role]
        results["exploitability"][f"{role}/{name}"] = {"start": e[start], "share_of_max": share,
                                                       "mean": e.mean(), "max": e.max()}
        print(f"  {role + ' ' + name:<24}{e[start]:>11.4f}{share:>10.0%}{e.mean():>9.4f}{e.max():>9.4f}")

# ------------------------------------------------------------------ per-state comparison with minimax
# One-step loss: how much worse a state's strategy does than V*(s) against the worst reply, with the
# future valued at V*. Unlike distance to *our* minimax policy, it doesn't care which equilibrium you play.
print("\nPer state, split by whether that player's equilibrium move is pure or mixed")
print(f"  {'policy':<20}{'states':<10}{'n':>5}{'one-step loss':>15}{'top prob':>10}{'pure answers':>14}")
for role in ROLES:
    is_mixed = policies[role]["minimax"].max(1) < 0.999
    results["per_state"][role] = {}
    for name in ["minimax", *players]:
        pi = policies[role][name]
        if role == "pursuer":
            loss = V - np.einsum("sab,sa->sb", Q, pi).min(1)
        else:
            loss = np.einsum("sab,sb->sa", Q, pi).max(1) - V
        loss = np.round(loss, 6) + 0.0
        results["per_state"][role][name] = {}
        for label, mask in (("pure eq", ~is_mixed), ("mixed eq", is_mixed)):
            row = {"n": int(mask.sum()), "one_step_loss": loss[mask].mean(),
                   "top_prob": pi[mask].max(1).mean(), "pure_answers": (pi[mask].max(1) >= 0.99).mean()}
            results["per_state"][role][name][label] = row
            print(f"  {role + ' ' + name:<20}{label:<10}{row['n']:>5}{row['one_step_loss']:>15.4f}"
                  f"{row['top_prob']:>10.2f}{row['pure_answers']:>14.0%}")

# ------------------------------------------------------------------ matchups
names = ["minimax", *players, "greedy", "random"]
print(f"\nCapture rate / mean steps from the start state ({HORIZON}-step episodes); rows = pursuer, cols = evader")
print(f"  {'':<10}" + "".join(f"{n:>16}" for n in names))
for pn in names:
    row = f"  {pn:<10}"
    for en in names:
        cap, steps = capture_stats(game, policies["pursuer"][pn], policies["evader"][en], start, HORIZON)
        results["matchups"][f"{pn}_vs_{en}"] = {"capture_rate": cap, "mean_steps": steps}
        row += f"{cap:>9.1%} /{steps:>5.1f}"
    print(row)

# ------------------------------------------------------------------ cost
print("\nCalls (latency measured under concurrent requests)")
for name in players:
    recs = [caches[name][cache_key(game, k, r)] for r in ROLES for k in range(len(game.states))]
    c = {"n": len(recs), "models": sorted({r["model"] for r in recs}),
         "median_latency_s": statistics.median(r["latency_s"] for r in recs),
         "mean_input_tokens": statistics.mean(r["input_tokens"] for r in recs),
         "mean_output_tokens": statistics.mean(r["output_tokens"] for r in recs),
         "total_input_tokens": sum(r["input_tokens"] for r in recs),
         "total_output_tokens": sum(r["output_tokens"] for r in recs)}
    results["calls"][name] = c
    print(f"  {name}: {c['n']} calls ({', '.join(c['models'])}), median latency {c['median_latency_s']:.2f}s, "
          f"{c['mean_input_tokens']:.0f} in / {c['mean_output_tokens']:.0f} out tokens per call "
          f"({c['total_input_tokens']:,} / {c['total_output_tokens']:,} total)")

out = RESULTS / f"agents_{MAP}.json"
out.write_text(json.dumps(results, indent=2, default=float))
print(f"\nsaved {out.relative_to(HERE)}")
