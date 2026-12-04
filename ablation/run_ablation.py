"""Prompt ablation: does telling the models their probabilities are a mixed strategy make them mix?

    python run_ablation.py                         # query v2 for Jev and the LLM on 5x5 (1,680 calls), compare
    python run_ablation.py --no-query              # compare from the caches only (free)
    python run_ablation.py --limit 1               # smoke test: first state only, prints the v2 instructions
    python run_ablation.py --llm-runs 2            # a second v2 run of the LLM (replicate r2)
    python run_ablation.py --maps 5x5_pillars 7x7_ring

v1 is the study's neutral prompt (answers in ../phase3/results/, repeat runs in ../uncertainty/results/).
v2 appends one paragraph to the instructions of both models (`agents.FRAMING["v2"]`): the answer is
played as a mixed strategy against an opponent who knows the probabilities. Same model, settings, map
rendering and move descriptions.

Outcome measures, fixed before looking at v2:
  1. evader exploitability from the start (the main game-theoretic metric; pursuer exploitability saturates)
  2. top-move probability gap, pure-equilibrium states minus states that require mixing (minimax ~0.3)
  3. one-step loss in pure states and in mixing-required states
  plus pursuer capture vs the minimax evader.
Every available run is shown side by side, so the spread between runs of the *same* prompt (the noise
floor: the LLM answers differently each time) can be compared with the difference between prompts.
Changes are also paired by state (after - before in the same state), with a stratified bootstrap CI.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "phase2", ROOT / "phase3"):
    sys.path.insert(0, str(p))
from agents import (  # noqa: E402
    JevPlayer, LLMPlayer, build_question, cache_key, cache_path, load_cache, policy_from_cache, query)
from evaluate import ROLES, evaluate_map, one_step_loss  # noqa: E402
from game import Game, greedy_policy, random_policy  # noqa: E402
from maps import MAPS, start_cells  # noqa: E402
from solver import requires_mixing, shapley  # noqa: E402

GAMMA, PURSUER_MOVES, HORIZON = 0.95, "8", 30  # same as phase 3
B, SEED = 10_000, 0
MAX_RUNS = 9  # repeat runs are looked for up to this replicate number

parser = argparse.ArgumentParser()
parser.add_argument("--maps", nargs="+", choices=list(MAPS), default=["5x5_pillars"])
parser.add_argument("--version", default="v2")
parser.add_argument("--players", nargs="+", choices=["jev", "llm"], default=["jev", "llm"])
parser.add_argument("--llm-runs", type=int, default=1, help="v2 runs of the LLM to query (replicates 1..N)")
parser.add_argument("--no-query", action="store_true")
parser.add_argument("--limit", type=int, help="query only the first N states (smoke test)")
parser.add_argument("--jev-concurrency", type=int, default=8)   # same as phase 3
parser.add_argument("--llm-concurrency", type=int, default=24)
parser.add_argument("--llm-model", default="gpt-5.4-mini")
parser.add_argument("--reasoning-effort", default="low")
parser.add_argument("--service-tier", choices=["flex"], help="OpenAI service tier for new LLM calls (flex = half price)")
args = parser.parse_args()

V2 = args.version
concurrency = {"jev": args.jev_concurrency, "llm": args.llm_concurrency}
(HERE / "results").mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)


def make_player(name: str, replicate: int = 1):
    return (LLMPlayer(args.llm_model, args.reasoning_effort, replicate=replicate, service_tier=args.service_tier)
            if name == "llm"
            else JevPlayer(replicate=replicate))


def run_tag(name: str, version: str, r: int) -> str:
    return f"{name}-{version}" + (f"-r{r}" if r > 1 else "")


def boot(idx: np.ndarray) -> np.ndarray:
    """B bootstrap resamples (rows) of the index array idx."""
    return idx[rng.integers(0, len(idx), (B, len(idx)), dtype=np.int32)]


def paired_change(x1: np.ndarray, x2: np.ndarray, mask: np.ndarray):
    """Mean of x2 - x1 over the states in mask, with a bootstrap CI."""
    d = (x2 - x1)[mask]
    return float(d.mean()), np.percentile(d[boot(np.arange(len(d)))].mean(1), [2.5, 97.5]).tolist()


def gap_change(t1: np.ndarray, t2: np.ndarray, mixed: np.ndarray):
    """Change in (mean top prob in pure states - in mixed states), stratified paired bootstrap CI."""
    ip, im = boot(np.flatnonzero(~mixed)), boot(np.flatnonzero(mixed))
    gap = lambda t: t[~mixed].mean() - t[mixed].mean()  # noqa: E731
    samples = (t2[ip].mean(1) - t2[im].mean(1)) - (t1[ip].mean(1) - t1[im].mean(1))
    return float(gap(t2) - gap(t1)), np.percentile(samples, [2.5, 97.5]).tolist()


summary = {"version": V2, "B": B, "seed": SEED, "maps": {}}
for map_name in args.maps:
    game = Game(MAPS[map_name], gamma=GAMMA, pursuer_moves=PURSUER_MOVES)
    start = game.state_of(*start_cells(game))
    V, X, Y, _ = shapley(game)
    Q = game.q_values(V)
    mixed = requires_mixing(V, Q)
    if args.limit:
        print("v2 instructions (pursuer, first state):\n" + build_question(game, 0, "pursuer", V2)[1] + "\n")

    # ---------------------------------------------------------------- query v2 runs
    if not args.no_query:
        for name in args.players:
            for r in range(1, (args.llm_runs if name == "llm" else 1) + 1):
                path = cache_path(HERE / "results", make_player(name, r), map_name, V2)
                states = range(args.limit) if args.limit else None
                _, failed = asyncio.run(query(make_player(name, r), game, ROLES, path, states=states,
                                              concurrency=concurrency[name], version=V2))
                if failed:
                    print(f"  {failed} {run_tag(name, V2, r)} calls failed; rerun to fill them in")

    # ---------------------------------------------------------------- load every complete run of v1 and v2
    caches, incomplete = {}, []
    for name in args.players:
        for version, first_dir, repeat_dir in (("v1", ROOT / "phase3" / "results", ROOT / "uncertainty" / "results"),
                                               (V2, HERE / "results", HERE / "results")):
            for r in range(1, MAX_RUNS + 1):
                path = cache_path(first_dir if r == 1 else repeat_dir, make_player(name, r), map_name, version)
                if not path.exists():
                    continue
                cache = load_cache(path)
                missing = sum(cache_key(game, k, ro) not in cache for ro in ROLES for k in range(len(game.states)))
                tag = run_tag(name, version, r)
                print(f"{map_name} {tag}: {len(cache)} answers, {missing} missing")
                if missing:
                    incomplete.append(tag)
                else:
                    caches[tag] = cache
    if incomplete:
        sys.exit(f"incomplete runs {incomplete}; rerun (without --no-query) to fill them in before comparing")

    # ---------------------------------------------------------------- evaluate
    policies = {}
    for role in ROLES:
        policies[role] = {"minimax": X if role == "pursuer" else Y}
        policies[role].update({tag: policy_from_cache(game, c, role) for tag, c in caches.items()})
        policies[role].update({f"{tag}-argmax": policy_from_cache(game, c, role, argmax=True)
                               for tag, c in caches.items()})
        policies[role]["greedy"] = greedy_policy(game, role)
        policies[role]["random"] = random_policy(game, role)
    res = evaluate_map(game, V, X, Y, start, policies, HORIZON)
    get = lambda n, role, key: res["policies"][n][role][key]  # noqa: E731
    gap = lambda n, role: get(n, role, "top_prob_pure") - get(n, role, "top_prob_mixed")  # noqa: E731

    cols = list(caches) + ["minimax", "greedy"]
    rows = [("evader exploitability (share)", lambda n: get(n, "evader", "expl_share"), "{:.0%}"),
            ("pursuer capture vs minimax", lambda n: get(n, "pursuer", "capture_vs_minimax"), "{:.0%}"),
            ("evader steps vs minimax", lambda n: get(n, "evader", "steps_vs_minimax"), "{:.1f}")]
    for role in ROLES:
        rows += [(f"{role} one-step loss, pure states", lambda n, ro=role: get(n, ro, "loss_pure"), "{:.4f}"),
                 (f"{role} one-step loss, mixed states", lambda n, ro=role: get(n, ro, "loss_mixed"), "{:.4f}"),
                 (f"{role} top prob, pure states", lambda n, ro=role: get(n, ro, "top_prob_pure"), "{:.3f}"),
                 (f"{role} top prob, mixed states", lambda n, ro=role: get(n, ro, "top_prob_mixed"), "{:.3f}"),
                 (f"{role} gap / minimax gap", lambda n, ro=role: gap(n, ro) / gap("minimax", ro), "{:.0%}"),
                 (f"{role} single-move answers, pure", lambda n, ro=role: get(n, ro, "pure_answers_pure"), "{:.0%}"),
                 (f"{role} single-move answers, mixed", lambda n, ro=role: get(n, ro, "pure_answers_mixed"), "{:.0%}")]
    rows += [("(top move only) evader exploitability", lambda n: get(n + "-argmax", "evader", "expl_share"), "{:.0%}"),
             ("(top move only) pursuer capture", lambda n: get(n + "-argmax", "pursuer", "capture_vs_minimax"), "{:.0%}")]
    print(f"\n== {map_name}: {len(game.states)} states, V*(start) = {V[start]:.3f}, requiring mixing: "
          f"pursuer {mixed['pursuer'].sum()}, evader {mixed['evader'].sum()}")
    print(f"  {'':<40}" + "".join(f"{c:>11}" for c in cols))
    for label, f, fmt in rows:
        cells = []
        for c in cols:
            try:
                cells.append(fmt.format(f(c)))
            except KeyError:  # minimax / greedy have no "-argmax" twin
                cells.append("")
        print(f"  {label:<40}" + "".join(f"{x:>11}" for x in cells))

    # ---------------------------------------------------------------- paired changes per state
    pairs = []
    for name in args.players:
        runs = {v: [t for t in caches if t == f"{name}-{v}" or t.startswith(f"{name}-{v}-r")] for v in ("v1", V2)}
        pairs += [(f"{a} -> {b} (prompt change)", a, b) for a in runs["v1"][:1] for b in runs[V2]]
        pairs += [(f"{a} -> {b} (same prompt)", runs[v][0], b) for v in ("v1", V2) for a in runs[v][:1]
                  for b in runs[v][1:]]
    changes = {}
    print("\n  Paired change per state (after - before), mean [95% bootstrap CI over states]")
    for label, a, b in pairs:
        for role in ROLES:
            mx = mixed[role]
            t1, t2 = policies[role][a].max(1), policies[role][b].max(1)
            l1, l2 = (one_step_loss(game, V, Q, policies[role][x], role) for x in (a, b))
            c = {"top_prob_pure": paired_change(t1, t2, ~mx), "top_prob_mixed": paired_change(t1, t2, mx),
                 "gap": gap_change(t1, t2, mx),
                 "loss_pure": paired_change(l1, l2, ~mx), "loss_mixed": paired_change(l1, l2, mx)}
            changes[f"{label} / {role}"] = c
            f = lambda k, d=3: f"{c[k][0]:+.{d}f} [{c[k][1][0]:+.{d}f}, {c[k][1][1]:+.{d}f}]"  # noqa: E731
            print(f"  {label:<38} {role:<8} top prob pure {f('top_prob_pure')}  mixed {f('top_prob_mixed')}"
                  f"  gap {f('gap')}\n  {'':<47} one-step loss pure {f('loss_pure', 4)}  mixed {f('loss_mixed', 4)}")

    calls = {}
    for tag, cache in caches.items():
        recs = list(cache.values())
        calls[tag] = {"n": len(recs), "models": sorted({r["model"] for r in recs}),
                      "median_latency_s": float(np.median([r["latency_s"] for r in recs])),
                      "total_input_tokens": sum(r["input_tokens"] for r in recs),
                      "total_output_tokens": sum(r["output_tokens"] for r in recs)}
    print("\n  Calls:\n" + "\n".join(f"    {t:<12} n={c['n']}  {', '.join(c['models'])}  median {c['median_latency_s']:.2f} s"
                                     f"  tokens in/out {c['total_input_tokens']:,} / {c['total_output_tokens']:,}"
                                     for t, c in calls.items()))
    summary["maps"][map_name] = {"metrics": res["policies"], "changes": changes, "calls": calls}

out = HERE / "results" / f"ablation_{V2}.json"
out.write_text(json.dumps(summary, indent=2, default=float))
print(f"\nsaved {out.relative_to(HERE)}")
