"""Multi-move plans in the real-time game: Jev (pursuer, one move per decision) vs an evader that decides
a plan of several moves per call, carried out at a fixed pace.

    python plan_demo.py live --size 15 --layout mazes --variant 1        # watch a game
    python plan_demo.py sweep --layout mazes --games 4                   # LLM planner, 4 mazes per size
    python plan_demo.py sweep --layout mazes --games 4 --evader random   # control with the same timing
    python plan_demo.py compare --layout mazes                           # LLM vs controls (+ single-move runs)

Defaults: pipeline mode, plans of 5 moves, a move every 0.1 s, 30 s games, gpt-5.4-nano (reasoning none).
For --layout mazes, game g of a sweep plays maze variant g, the same mazes as real_time_demo's sweeps.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

HERE = Path(__file__).resolve().parent
RT = HERE.parent / "real_time_demo"
sys.path[:0] = [str(HERE), str(RT), str(HERE.parent / "viewer")]
import replay  # noqa: E402
from maps_rt import DEFAULT_SIZES, LAYOUTS, LiteGame, make_layout  # noqa: E402
from plan_engine import MODES, run_planned  # noqa: E402
from planners import LLMPlanner, RandomPlanner  # noqa: E402
from replay import render_board  # noqa: E402
from rt_engine import Match  # noqa: E402
from rt_players import PROVIDERS, JevLive  # noqa: E402

from maps import start_cells  # noqa: E402  (phase3, path set up by rt_players)

RESULTS = HERE / "results"
RT_RESULTS = RT / "results"
console = Console()


# ----------------------------------------------------------------------------- setup


def make_evader(args):
    if args.evader == "llm":
        return LLMPlanner(args.llm_provider, args.llm_model, args.plan_len, args.step_time, args.mode,
                          args.pursuer_rate, args.llm_base_url, args.max_tokens, args.reasoning_effort)
    return RandomPlanner(args.evader, args.plan_len, args.control_latency)


def config_tag(args) -> str:
    return f"{args.layout}_{args.mode}_K{args.plan_len}_step{args.step_time:g}"


def evader_tag(args) -> str:
    if args.evader == "llm":
        return f"llm-{args.llm_provider}-{args.llm_model}-{args.reasoning_effort or 'default'}"
    return f"{args.evader}-{args.control_latency:g}s"


def results_path(args) -> Path:
    return RESULTS / f"plan_{config_tag(args)}_{evader_tag(args)}.jsonl"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def med(xs):
    xs = [x for x in xs if x == x]
    return statistics.median(xs) if xs else float("nan")


def load_game(layout, size, variant):
    try:
        return LiteGame(make_layout(layout, size, variant))
    except ValueError as ex:
        sys.exit(str(ex))


async def warm_up(jev, evader, rng):
    """One throwaway call per API player, so opening the connection isn't charged to the first move."""
    g = LiteGame(make_layout("pillars", 5))
    k = g.state_of(*start_cells(g))
    calls = [jev.decide(g, k, "pursuer", rng)]
    if isinstance(evader, LLMPlanner):
        calls.append(evader.plan(g, k, "evader", rng))
    await asyncio.gather(*calls)


def new_match(game, jev, evader, time_limit) -> Match:
    m = Match(game, game.state_of(*start_cells(game)), {"pursuer": jev.label, "evader": evader.label}, time_limit)
    m.started = time.monotonic()
    return m


def record(m: Match, args, size, g) -> dict:
    P, E = m.side["pursuer"], m.side["evader"]
    return {"size": size, "game": g, "layout": args.layout, "mode": args.mode, "plan_len": args.plan_len,
            "step_time": args.step_time, "time_limit": args.time_limit, "result": m.result, "t_end": m.t_end,
            "jev_moves": P.decisions, "evader_moves": E.decisions, "plans": E.plans,
            "plan_median_latency": med(E.plan_latencies), "jev_median_latency": med(P.latencies),
            "stale_median": med(E.stale), "jev_errors": P.errors, "evader_errors": E.errors,
            "evader": evader_tag(args), "when": time.strftime("%Y-%m-%d %H:%M:%S")}


# ----------------------------------------------------------------------------- live view


def render(m: Match, game, now, title, jev, evader, args):
    P, E = m.side["pursuer"], m.side["evader"]
    board = Panel(render_board(game, game.cells[P.pos], game.cells[E.pos], P.trail, E.trail,
                               m.result == "caught" and P.pos == E.pos),
                  title=title, border_style="grey50", expand=False)
    t = Table.grid(padding=(0, 2))
    t.add_column(style="dim")
    t.add_column()
    t.add_row(Text("Pursuer", "bold red3"), Text(jev.label, "red3"))
    t.add_row("moves", str(P.decisions))
    t.add_row("median latency", f"{np.median(P.latencies):.2f}s" if P.latencies else "-")
    t.add_row("", "")
    t.add_row(Text("Evader", "bold dodger_blue2"), Text(evader.label, "dodger_blue2"))
    t.add_row("mode", f"{args.mode}: plans of {args.plan_len}, a move every {args.step_time:g}s")
    planning = getattr(E, "planning", False) and m.result is None
    t.add_row("status", Text(f"planning {now - E.thinking_since:.1f}s" if planning else "-", "dodger_blue2"))
    lats = getattr(E, "plan_latencies", [])
    t.add_row("plans", f"{len(lats)}  (median {np.median(lats):.2f}s)" if lats else "0")
    t.add_row("moves", str(E.decisions))
    queue = [game.actions["evader"][a] for a, _ in list(getattr(E, "queue", []))[:8]]
    t.add_row("queued", ", ".join(queue) or "-")
    if E.errors:
        t.add_row("errors", Text(f"{E.errors}  {E.last_error}", "yellow"))
    parts = [Text(f"t = {min(now, m.time_limit):5.1f} s / {m.time_limit:g} s", "bold"), Text(""), t, Text("")]
    if m.result == "caught":
        parts.append(Text(f"CAUGHT at {m.t_end:.1f} s", "bold yellow"))
    elif m.result == "time":
        parts.append(Text(f"ESCAPED: survived {m.time_limit:g} s", "bold green"))
    grid = Table.grid(padding=(0, 2))
    grid.add_row(board, Group(*parts))
    return grid


async def live(args):
    rng = np.random.default_rng(args.seed)
    jev, evader = JevLive(), make_evader(args)
    if args.size > 7:
        replay.CELL_W, replay.CELL_H = 3, 1  # compact board for big maps
    async with jev, evader:
        with console.status("warming up API connections..."):
            await warm_up(jev, evader, rng)
        for g in range(args.games):
            variant = args.variant + g
            game = load_game(args.layout, args.size, variant)
            m = new_match(game, jev, evader, args.time_limit)
            title = f"{args.size}x{args.size} {args.layout}" + (f" #{variant}" if args.layout == "mazes" else "")
            task = asyncio.create_task(
                run_planned(game, m, jev, evader, args.step_time, args.mode, args.plan_len, rng))
            with Live(render(m, game, 0.0, title, jev, evader, args), console=console, auto_refresh=False) as lv:
                while not task.done():
                    lv.update(render(m, game, time.monotonic() - m.started, title, jev, evader, args), refresh=True)
                    await asyncio.sleep(0.05)
                await task
                lv.update(render(m, game, m.t_end, title, jev, evader, args), refresh=True)
            E = m.side["evader"]
            outcome = "survived" if m.result == "time" else f"caught at {m.t_end:.1f}s"
            console.print(f"\n{outcome}: Jev {m.side['pursuer'].decisions} moves; evader {E.decisions} moves "
                          f"from {E.plans} plans")


# ----------------------------------------------------------------------------- sweep


async def sweep(args):
    path = results_path(args)
    saved = load(path)
    rng = np.random.default_rng(args.seed)
    jev, evader = JevLive(), make_evader(args)
    async with jev, evader:
        await warm_up(jev, evader, rng)
        for size in args.sizes:
            have = sum(r["size"] == size and r["time_limit"] == args.time_limit for r in saved)
            for g in range(have, args.games):
                game = load_game(args.layout, size, g)
                m = new_match(game, jev, evader, args.time_limit)
                await run_planned(game, m, jev, evader, args.step_time, args.mode, args.plan_len, rng)
                rec = record(m, args, size, g)
                with path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                saved.append(rec)
                outcome = "SURVIVED" if m.result == "time" else f"caught at {m.t_end:5.1f}s"
                errs = f"  (errors: jev {rec['jev_errors']}, evader {rec['evader_errors']})" \
                    if rec["jev_errors"] or rec["evader_errors"] else ""
                print(f"  {size:>2}x{size:<2} game {g + 1}/{args.games}: {outcome}   Jev {rec['jev_moves']} moves, "
                      f"evader {rec['evader_moves']} moves / {rec['plans']} plans{errs}", flush=True)


def report(args):
    rows = [r for r in load(results_path(args)) if r["time_limit"] == args.time_limit]
    if not rows:
        print("no saved games for these settings")
        return
    print(f"\n{config_tag(args)}, {args.time_limit:g} s: Jev pursuer vs {rows[0]['evader']} evader")
    print(f"  {'map':>7} {'games':>6} {'survived':>9} {'median end':>11} {'Jev moves':>10} {'evader moves':>13} "
          f"{'plans':>6} {'plan latency':>13} {'Jev moves per plan':>19}")
    for size in sorted({r["size"] for r in rows}):
        rs = [r for r in rows if r["size"] == size]
        surv = sum(r["result"] == "time" for r in rs)
        print(f"  {size:>3}x{size:<3} {len(rs):>6} {surv:>5}/{len(rs):<3} {med([r['t_end'] for r in rs]):>10.1f}s"
              f" {np.mean([r['jev_moves'] for r in rs]):>10.0f} {np.mean([r['evader_moves'] for r in rs]):>13.0f}"
              f" {np.mean([r['plans'] for r in rs]):>6.1f} {med([r['plan_median_latency'] for r in rs]):>12.2f}s"
              f" {med([r['stale_median'] for r in rs]):>19.1f}")


# ----------------------------------------------------------------------------- compare


def compare(args):
    """Planners (this folder) next to the single-move LLM and still/wander controls (real_time_demo), same maps."""
    cols = {}
    for path in sorted(RESULTS.glob(f"plan_{config_tag(args)}_*.jsonl")):
        tag = path.stem.removeprefix(f"plan_{config_tag(args)}_")
        name = "LLM planner" if tag.startswith("llm-") else f"{tag.split('-')[0]} planner"
        cols[name] = load(path)
    for path in sorted(RT_RESULTS.glob(f"size_sweep_{args.layout}_*.jsonl")):
        tag = path.stem.removeprefix(f"size_sweep_{args.layout}_")
        kind = tag.split("-")[0]
        cols["LLM 1 move" if kind == "openai" or kind not in ("still", "wander") else kind] = load(path)
    cols = {n: {(r["size"], r["game"]): r for r in rs if r["time_limit"] == args.time_limit} for n, rs in cols.items()}
    cols = {n: rs for n, rs in cols.items() if rs}
    if not cols:
        sys.exit("nothing to compare for these settings")
    order = sorted(cols, key=lambda n: (not n.endswith("planner"), not n.startswith("LLM"), n))
    sizes = sorted({s for rs in cols.values() for s, _ in rs})
    W = 17
    print(f"\n{args.layout}, {args.time_limit:g} s limit, planners: {args.mode}, plans of {args.plan_len}, "
          f"a move every {args.step_time:g}s. Survived (median end):")
    print(f"  {'map':<8}" + "".join(f"{n:>{W}}" for n in order))
    totals = {n: [0, 0] for n in order}
    for size in sizes:
        cells = []
        for n in order:
            rs = [r for (s, _), r in cols[n].items() if s == size]
            if not rs:
                cells.append("-")
                continue
            surv = sum(r["result"] == "time" for r in rs)
            totals[n][0] += surv
            totals[n][1] += len(rs)
            cells.append(f"{surv}/{len(rs)} ({med([r['t_end'] for r in rs]):.1f}s)")
        print(f"  {f'{size}x{size}':<8}" + "".join(f"{c:>{W}}" for c in cells))
    print(f"  {'total':<8}" + "".join(f"{f'{a}/{b}':>{W}}" for a, b in totals.values()))
    print("\nPer map: SURVIVED, or when Jev caught the evader")
    print(f"  {'map':<8}{'#':>3}" + "".join(f"{n:>{W}}" for n in order))
    for size in sizes:
        for g in sorted({g for rs in cols.values() for s, g in rs if s == size}):
            cells = []
            for n in order:
                r = cols[n].get((size, g))
                cells.append("-" if r is None else "SURVIVED" if r["result"] == "time" else f"{r['t_end']:.1f}s")
            print(f"  {f'{size}x{size}':<8}{g:>3}" + "".join(f"{c:>{W}}" for c in cells))


# ----------------------------------------------------------------------------- CLI


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--layout", choices=list(LAYOUTS), default="mazes")
    common.add_argument("--mode", choices=MODES, default="pipeline")
    common.add_argument("--plan-len", type=int, default=5, help="moves per plan (K)")
    common.add_argument("--step-time", type=float, default=0.1, help="seconds between the evader's planned moves")
    common.add_argument("--time-limit", type=float, default=30.0)
    common.add_argument("--evader", choices=["llm", "random", "still"], default="llm",
                        help="llm, or a control planner with --control-latency thinking time")
    common.add_argument("--control-latency", type=float, default=0.6, help="control planners' thinking time (s)")
    common.add_argument("--pursuer-rate", type=float, default=0.1, help="pursuer speed stated in the LLM's prompt")
    common.add_argument("--llm-provider", choices=list(PROVIDERS), default="openai")
    common.add_argument("--llm-model", default="gpt-5.4-nano")
    common.add_argument("--reasoning-effort", default="none")
    common.add_argument("--llm-base-url", default=None)
    common.add_argument("--max-tokens", type=int, default=None)
    common.add_argument("--seed", type=int, default=None)
    lv = sub.add_parser("live", parents=[common], help="watch games in the terminal")
    lv.add_argument("--size", type=int, default=15)
    lv.add_argument("--variant", type=int, default=0, help="maze number for --layout mazes")
    lv.add_argument("--games", type=int, default=1)
    sw = sub.add_parser("sweep", parents=[common], help="play and save games across map sizes")
    sw.add_argument("--sizes", type=int, nargs="+", default=None, help="default: the layout's usual sizes")
    sw.add_argument("--games", type=int, default=4, help="games per size (saved games count toward this)")
    sw.add_argument("--report", action="store_true", help="print the table from saved games only")
    sub.add_parser("compare", parents=[common], help="LLM planner vs controls, plus real_time_demo's sweeps")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    try:
        if args.cmd == "live":
            asyncio.run(live(args))
        elif args.cmd == "sweep":
            args.sizes = args.sizes or DEFAULT_SIZES[args.layout]
            for size in args.sizes:
                load_game(args.layout, size, 0)  # validate sizes before playing
            if not args.report:
                asyncio.run(sweep(args))
            report(args)
            print(f"\nsaved games: {results_path(args).relative_to(HERE)}")
        else:
            compare(args)
    except KeyboardInterrupt:
        print("\nstopped; finished games are saved")


if __name__ == "__main__":
    main()
