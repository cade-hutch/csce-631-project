"""Phase 3: minimax, Jev, the LLM, greedy and random on all three maps.

    python run_maps.py                          # query anything not cached, then evaluate every map
    python run_maps.py --no-query               # evaluate from the caches only (free)
    python run_maps.py --players jev            # one player
    python run_maps.py --maps 6x6_walls         # one map

Uses the phase-1 solver (../game.py, ../solver.py) and the phase-2 players and prompt
(../phase2/agents.py, keys in ../phase2/.env). The 5x5 answers were copied from phase 2.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "phase2"))
from agents import (  # noqa: E402
    PROMPT_VERSION, JevPlayer, LLMPlayer, cache_key, cache_path, load_cache, policy_from_cache, query)
from evaluate import ROLES, evaluate_map  # noqa: E402
from game import Game, greedy_policy, random_policy  # noqa: E402
from maps import MAPS, start_cells  # noqa: E402
from solver import shapley  # noqa: E402

GAMMA = 0.95
PURSUER_MOVES = "8"
HORIZON = 30
RESULTS = HERE / "results"

parser = argparse.ArgumentParser()
parser.add_argument("--maps", nargs="+", choices=list(MAPS), default=list(MAPS))
parser.add_argument("--players", nargs="+", choices=["jev", "llm"], default=["jev", "llm"])
parser.add_argument("--no-query", action="store_true", help="don't call any API; use cached answers only")
parser.add_argument("--jev-concurrency", type=int, default=8)
parser.add_argument("--llm-concurrency", type=int, default=24)
parser.add_argument("--llm-model", default="gpt-5.4-mini")
parser.add_argument("--reasoning-effort", default="low")
args = parser.parse_args()

players = {"jev": JevPlayer(), "llm": LLMPlayer(args.llm_model, args.reasoning_effort)}
players = {name: players[name] for name in args.players}
concurrency = {"jev": args.jev_concurrency, "llm": args.llm_concurrency}
RESULTS.mkdir(exist_ok=True)

# ------------------------------------------------------------------ solve, query, evaluate each map
games, summary = {}, {"gamma": GAMMA, "horizon": HORIZON, "prompt_version": PROMPT_VERSION,
                      "players": {n: p.cache_tag for n, p in players.items()}, "maps": {}}
for map_name in args.maps:
    game = Game(MAPS[map_name], gamma=GAMMA, pursuer_moves=PURSUER_MOVES)
    start = game.state_of(*start_cells(game))
    t0 = time.time()
    V, X, Y, sweeps = shapley(game)
    print(f"\n== {map_name}: {len(game.cells)} cells, {len(game.states)} states, "
          f"solved in {time.time() - t0:.0f}s ({sweeps} sweeps), V*(start) = {V[start]:.3f}")

    caches = {}  # only players with an answer for every (state, role) on this map
    for name, player in players.items():
        path = cache_path(RESULTS, player, map_name)
        if not args.no_query:
            _, failures = asyncio.run(query(player, game, ROLES, path, concurrency=concurrency[name]))
            if failures:
                print(f"  {failures} {name} calls failed; rerun later to fill them in (the rest are cached)")
        cache = load_cache(path)
        missing = sum(cache_key(game, k, r) not in cache for r in ROLES for k in range(len(game.states)))
        if missing:
            print(f"  {name}: {missing} answers missing on {map_name}, so {name} is left out of this map")
            continue
        caches[name] = cache

    policies = {}
    for role in ROLES:
        policies[role] = {"minimax": X if role == "pursuer" else Y}
        for name in caches:
            policies[role][name] = policy_from_cache(game, caches[name], role)
        for name in caches:
            policies[role][f"{name}-argmax"] = policy_from_cache(game, caches[name], role, argmax=True)
        policies[role]["greedy"] = greedy_policy(game, role)
        policies[role]["random"] = random_policy(game, role)

    res = evaluate_map(game, V, X, Y, start, policies, HORIZON)
    res.update({"grid": game.grid, "start": start_cells(game), "sweeps": sweeps, "calls": {}})
    for name in caches:
        recs = [caches[name][cache_key(game, k, r)] for r in ROLES for k in range(len(game.states))]
        res["calls"][name] = {
            "n": len(recs), "models": sorted({r["model"] for r in recs}),
            "median_latency_s": statistics.median(r["latency_s"] for r in recs),
            "mean_input_tokens": statistics.mean(r["input_tokens"] for r in recs),
            "mean_output_tokens": statistics.mean(r["output_tokens"] for r in recs),
            "total_input_tokens": sum(r["input_tokens"] for r in recs),
            "total_output_tokens": sum(r["output_tokens"] for r in recs)}
    summary["maps"][map_name] = res
    games[map_name] = game

# ------------------------------------------------------------------ tables across maps
maps = list(summary["maps"])
names = list(dict.fromkeys(n for m in maps for n in summary["maps"][m]["policies"]))  # union, in order
W = 14


def table(title, rows, fmt):
    """One row per (label, getter); a getter that hits a player missing on that map prints '-'."""
    print(f"\n{title}")
    print(f"  {'':<14}" + "".join(f"{m:>{W}}" for m in maps))
    for label, get in rows:
        cells = []
        for m in maps:
            try:
                cells.append(fmt(get(summary["maps"][m])))
            except KeyError:
                cells.append("-")
        print(f"  {label:<14}" + "".join(f"{c:>{W}}" for c in cells))


pct = "{:.0%}".format
num = "{:.3f}".format
table("Map", [("states", lambda r: str(r["num_states"])), ("V*(start)", lambda r: f"{r['value_start']:.3f}"),
              ("mixed states", lambda r: f"{r['mixed_fraction']:.0%}")], str)
P = lambda n, role, key: (lambda r: r["policies"][n][role][key])  # noqa: E731
table("Evader exploitability from start (share of worst possible; 0% = equilibrium)",
      [(n, P(n, "evader", "expl_share")) for n in names], pct)
table("Pursuer exploitability from start (share of worst possible) -- saturates at ~100%",
      [(n, P(n, "pursuer", "expl_share")) for n in names], pct)
table(f"Pursuer: capture rate vs the minimax evader ({HORIZON} steps)",
      [(n, P(n, "pursuer", "capture_vs_minimax")) for n in names], pct)
table(f"Evader: mean steps survived vs the minimax pursuer ({HORIZON}-step cap)",
      [(n, P(n, "evader", "steps_vs_minimax")) for n in names], "{:.1f}".format)
for role in ROLES:
    table(f"{role.capitalize()} one-step loss, mean over states (0 = equilibrium)",
          [(n, P(n, role, "loss_all")) for n in names if n != "minimax"], num)
for role in ROLES:
    rows = []
    for n in players:
        rows += [(f"{n} pure-eq", P(n, role, "loss_pure")), (f"{n} mixed-eq", P(n, role, "loss_mixed"))]
    table(f"{role.capitalize()} one-step loss in states whose equilibrium is pure vs mixed", rows, num)
for role in ROLES:
    rows = [("minimax mixed", P("minimax", role, "top_prob_mixed"))]
    for n in players:
        rows += [(f"{n} pure-eq", P(n, role, "top_prob_pure")), (f"{n} mixed-eq", P(n, role, "top_prob_mixed"))]
    table(f"{role.capitalize()} top-move probability (minimax: 1.00 in pure-eq states)", rows, "{:.2f}".format)
table("Calls: median latency (s) / mean output tokens",
      [(n, (lambda n: lambda r: f"{r['calls'][n]['median_latency_s']:.2f} / {r['calls'][n]['mean_output_tokens']:.0f}")(n))
       for n in players], str)

out = RESULTS / "summary.json"
out.write_text(json.dumps(summary, indent=2, default=float))
print(f"\nsaved {out.relative_to(HERE)}")
