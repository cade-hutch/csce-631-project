"""Map-size sweep: Jev (fast) pursues an LLM evader (slower, assumed smarter) in real time.
How big must the map be before the LLM evader survives?

    python size_sweep.py --layout rooms           # pilot: 3 games per size, 60 s limit
    python size_sweep.py --layout rooms --games 10   # tops every size up to 10 games (saved games are kept)
    python size_sweep.py --layout maze --sizes 27 31 --games 5
    python size_sweep.py --layout rooms --report  # print the table from saved games, no API calls

Every game is a live, wall-clock game, played one at a time so the latencies are real. Each finished game
is one line in results/size_sweep_<layout>_<llm>.jsonl; rerunning only plays games that aren't saved yet.
Layouts (maps_rt.py) keep the same structure at every size: pillars (open), rooms (3x3 rooms with a door in
every wall), maze (braided maze, one fixed maze per size), mazes (a different maze for each game number,
the same mazes for every evader). Jev starts top-left, the evader bottom-right.

Controls: --evader still / wander replace the LLM with an evader that never moves / moves randomly, at
the LLM's speed. Survival above theirs is what the LLM's decisions add; survival they also get means Jev
got lost.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from maps_rt import DEFAULT_SIZES, LAYOUTS, LiteGame, make_layout, pillar_map  # noqa: E402
from rt_engine import ROLES, Match, run_live  # noqa: E402
from rt_players import CONTROL_PLAYERS, PROVIDERS, ChatLLMLive, ControlPlayer, JevLive  # noqa: E402

from maps import start_cells  # noqa: E402  (phase3, path set up by rt_players)

RESULTS = HERE / "results"


def results_path(args) -> Path:
    if args.evader == "llm":
        tag = f"{args.llm_provider}-{args.llm_model}-{args.reasoning_effort or 'default'}"
    else:
        tag = f"{args.evader}-{args.control_latency:g}s"
    return RESULTS / f"size_sweep_{args.layout}_{tag}.jsonl"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def med(xs):
    xs = [x for x in xs if x == x]  # drop NaN (a side that never finished a move has no latency)
    return statistics.median(xs) if xs else float("nan")


async def play(args, path: Path):
    jev = JevLive()
    if args.evader == "llm":
        llm = ChatLLMLive(args.llm_provider, args.llm_model, args.llm_base_url, args.max_tokens, args.reasoning_effort)
    else:  # a no-intelligence evader at a fixed speed, as a control
        llm = ControlPlayer(args.evader, args.control_latency)
    players = {"pursuer": jev, "evader": llm}
    rng = np.random.default_rng(args.seed)
    saved = load(path)
    async with jev, llm:
        # one throwaway decision each so opening the connections isn't charged to the first move
        g5 = LiteGame(pillar_map(5))
        k5 = g5.state_of(*start_cells(g5))
        await asyncio.gather(jev.decide(g5, k5, "pursuer", rng), llm.decide(g5, k5, "evader", rng))
        for size in args.sizes:
            have = sum(r["size"] == size and r["time_limit"] == args.time_limit for r in saved)
            for g in range(have, args.games):
                game = LiteGame(make_layout(args.layout, size, variant=g))  # "mazes": maze variant g
                start = game.state_of(*start_cells(game))
                m = Match(game, start, {r: players[r].label for r in ROLES}, args.time_limit)
                await run_live(game, m, players, rng)
                P, E = m.side["pursuer"], m.side["evader"]
                rec = {
                    "size": size, "game": g, "layout": args.layout, "time_limit": args.time_limit, "result": m.result, "t_end": m.t_end,
                    "jev_moves": P.decisions, "llm_moves": E.decisions,
                    "jev_median_latency": med(P.latencies), "llm_median_latency": med(E.latencies),
                    "jev_moves_per_llm_move": med(E.stale),
                    "jev_errors": P.errors, "llm_errors": E.errors,
                    "llm": llm.label, "reasoning_effort": args.reasoning_effort, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                with path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                saved.append(rec)
                outcome = "SURVIVED" if m.result == "time" else f"caught at {m.t_end:5.1f}s"
                errs = f"  (errors: jev {P.errors}, llm {E.errors})" if P.errors or E.errors else ""
                print(f"  {size:>2}x{size:<2} game {g + 1}/{args.games}: {outcome}   "
                      f"Jev {P.decisions} moves, LLM {E.decisions} moves{errs}", flush=True)


def report(records: list[dict], time_limit: float, layout: str):
    rows = [r for r in records if r["time_limit"] == time_limit]
    if not rows:
        print("no saved games for this time limit")
        return
    print(f"\n{layout} maps: Jev pursuer vs {rows[0]['llm']} evader, live, {time_limit:g} s limit")
    print(f"  {'map':>7} {'games':>6} {'LLM survived':>13} {'median end':>11} {'Jev moves':>10} "
          f"{'LLM moves':>10} {'Jev/LLM move':>13} {'latency Jev / LLM':>19}")
    for size in sorted({r["size"] for r in rows}):
        rs = [r for r in rows if r["size"] == size]
        survived = sum(r["result"] == "time" for r in rs)
        print(f"  {size:>3}x{size:<3} {len(rs):>6} {survived:>6}/{len(rs):<2} ({survived / len(rs):>3.0%})"
              f" {med([r['t_end'] for r in rs]):>10.1f}s {np.mean([r['jev_moves'] for r in rs]):>10.0f}"
              f" {np.mean([r['llm_moves'] for r in rs]):>10.1f} {med([r['jev_moves_per_llm_move'] for r in rs]):>13.1f}"
              f" {med([r['jev_median_latency'] for r in rs]):>9.2f}s / {med([r['llm_median_latency'] for r in rs]):.2f}s")
    errs = sum(r["jev_errors"] + r["llm_errors"] for r in rows)
    if errs:
        print(f"  ({errs} API errors across these games; each costs the erring side ~0.5 s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", choices=list(LAYOUTS), default="pillars")
    ap.add_argument("--sizes", type=int, nargs="+", default=None,
                    help="map sizes (default: pillars 5-21, rooms/maze 7-23)")
    ap.add_argument("--games", type=int, default=3, help="games per size (saved games count toward this)")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--llm-provider", choices=list(PROVIDERS), default="openai")
    ap.add_argument("--evader", choices=["llm", *CONTROL_PLAYERS], default="llm",
                    help="llm, or a control: still (never moves) / wander (random moves) at --control-latency")
    ap.add_argument("--control-latency", type=float, default=0.52, help="seconds per move for a control evader "
                    "(default: gpt-5.4-nano's measured median)")
    ap.add_argument("--llm-model", default="gpt-5.4-nano")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--llm-base-url", default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--report", action="store_true", help="print the table from saved games only")
    args = ap.parse_args()
    args.sizes = args.sizes or DEFAULT_SIZES[args.layout]
    for size in args.sizes:
        try:
            make_layout(args.layout, size)
        except ValueError as ex:
            sys.exit(f"size {size}: {ex}")
    RESULTS.mkdir(exist_ok=True)
    path = results_path(args)
    if not args.report:
        try:
            asyncio.run(play(args, path))
        except KeyboardInterrupt:
            print("\nstopped; finished games are saved")
    report(load(path), args.time_limit, args.layout)
    print(f"\nsaved games: {path.relative_to(HERE)}")


if __name__ == "__main__":
    main()
