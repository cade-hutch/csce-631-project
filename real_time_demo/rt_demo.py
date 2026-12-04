"""Real-time pursuit-evasion: speed vs. decision quality.

    # live, wall clock, with a terminal view
    python rt_demo.py live --pursuer jev --evader minimax
    python rt_demo.py live --pursuer jev --evader llm --llm-provider groq --llm-model <model>

    # offline simulation from the study's saved answers and recorded latencies (free)
    python rt_demo.py sim --pursuer jev-cached --evader llm-cached --games 500
    python rt_demo.py sim --pursuer jev-cached --evader llm-cached --sweep evader=0.1,0.3,1,3
    python rt_demo.py sim --pursuer jev-cached --evader llm-cached --watch

    # how fast is each model on the game prompt?
    python rt_demo.py probe --llm-provider groq --models <model> <model> --jev

Players: live API: jev, llm.  Offline tables: minimax, greedy, random, jev-cached, llm-cached
(+ -argmax). Offline tables also work in live mode: they wait their latency, then move.
"""

import argparse
import asyncio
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
sys.path[:0] = [str(HERE), str(HERE.parent / "viewer")]
import replay  # noqa: E402
from maps_rt import LAYOUTS, LiteGame, make_layout  # noqa: E402
from replay import render_board  # noqa: E402
from rt_engine import OTHER, ROLES, Match, run_live, simulate  # noqa: E402
from rt_players import (  # noqa: E402
    CONTROL_PLAYERS, LIVE_PLAYERS, PROVIDERS, TABLE_PLAYERS, ChatLLMLive, ControlPlayer, JevLive, TablePlayer,
    make_table_player)

from game import Game  # noqa: E402  (path set up by rt_players)
from maps import MAPS, start_cells  # noqa: E402
from solver import shapley  # noqa: E402

COLOR = {"pursuer": "red3", "evader": "dodger_blue2"}
console = Console()


# ----------------------------------------------------------------------------- setup


def parse_latency_overrides(items) -> dict:
    out = {}
    for item in items or []:
        role, _, sec = item.partition("=")
        if role not in ROLES or not sec:
            sys.exit(f"--latency takes ROLE=SECONDS, e.g. evader=0.5 (got {item!r})")
        out[role] = float(sec)
    return out


def build_players(args, game, X, Y, live_ok: bool, overrides: dict) -> dict:
    players = {}
    for role in ROLES:
        spec = getattr(args, role)
        if spec in CONTROL_PLAYERS:
            if not live_ok:
                sys.exit(f"'{spec}' is a live-mode control; sim mode uses table players")
            players[role] = ControlPlayer(spec, overrides.get(role, args.local_latency))
        elif spec in LIVE_PLAYERS:
            if not live_ok:
                sys.exit(f"'{spec}' calls an API; in sim mode use {spec}-cached")
            players[role] = JevLive() if spec == "jev" else ChatLLMLive(
                args.llm_provider, args.llm_model, args.llm_base_url, args.max_tokens, args.reasoning_effort)
        else:
            players[role] = make_table_player(spec, game, args.map, role, X, Y, args.local_latency,
                                              overrides.get(role))
    return players


def load_game(args):
    """--size N: an N x N map of --layout (LiteGame: no state tables, live players only). Otherwise a study map."""
    if args.size:
        args.map = f"{args.size}x{args.size}_{args.layout}"
        if args.size > 7:
            replay.CELL_W, replay.CELL_H = 3, 1  # compact board so big maps fit the terminal
        try:
            return LiteGame(make_layout(args.layout, args.size, args.variant))
        except ValueError as ex:
            sys.exit(str(ex))
    return Game(MAPS[args.map])


def random_state(game, rng) -> int:
    return game.random_state(rng) if hasattr(game, "random_state") else int(rng.integers(len(game.states)))


def setup(args):
    game = load_game(args)
    X = Y = None  # the equilibrium, only needed by the minimax bot
    specs = (args.pursuer, args.evader)
    if isinstance(game, LiteGame):
        if any(spec not in LIVE_PLAYERS + CONTROL_PLAYERS for spec in specs):
            sys.exit("--size maps only support jev, llm, still and wander: no state tables or saved answers")
    elif "minimax" in specs:
        with console.status(f"solving {args.map}..."):
            _, X, Y, _ = shapley(game)
    corner = game.state_of(*start_cells(game))
    start = (lambda rng: random_state(game, rng)) if args.random_start else (lambda rng: corner)
    return game, X, Y, start


# ----------------------------------------------------------------------------- display


def render(m: Match, game, now: float, title: str, players: dict):
    P, E = m.side["pursuer"], m.side["evader"]
    caught_same_cell = m.result == "caught" and P.pos == E.pos
    board = Panel(render_board(game, game.cells[P.pos], game.cells[E.pos], P.trail, E.trail, caught_same_cell),
                  title=title, border_style="grey50", expand=False)
    parts = [Text(f"t = {min(now, m.time_limit):5.1f} s / {m.time_limit:g} s", "bold"), Text("")]
    for role in ROLES:
        s = m.side[role]
        parts.append(Text.assemble((f"{role.capitalize()}  ", f"bold {COLOR[role]}"), (s.label, COLOR[role]),
                                   (f"   [{players[role].latency_desc}]", "dim")))
        t = Table.grid(padding=(0, 2))
        t.add_column(style="dim")
        t.add_column()
        thinking = "" if m.result else f"{now - s.thinking_since:4.1f}s"
        t.add_row("status", Text(f"thinking {thinking}" if thinking else "-", COLOR[role]))
        t.add_row("decisions", str(s.decisions))
        t.add_row("median latency", f"{np.median(s.latencies):.2f}s" if s.latencies else "-")
        t.add_row("opp. moves per decision", f"{np.mean(s.stale):.1f}" if s.stale else "-")
        t.add_row("last move", s.last_move or "-")
        if s.errors:
            t.add_row("errors", Text(f"{s.errors}  {s.last_error}", "yellow"))
        parts += [t, Text("")]
    if m.result == "caught":
        parts.append(Text(f"CAUGHT at {m.t_end:.1f} s", "bold yellow"))
    elif m.result == "time":
        parts.append(Text(f"ESCAPED: survived {m.time_limit:g} s", "bold green"))
    grid = Table.grid(padding=(0, 2))
    grid.add_row(board, Group(*parts))
    return grid


def summary_line(m: Match) -> str:
    res = f"caught at {m.t_end:.1f}s" if m.result == "caught" else f"evader survived {m.time_limit:g}s"
    sides = "; ".join(
        f"{r} {m.side[r].label}: {m.side[r].decisions} decisions"
        + (f", median {np.median(m.side[r].latencies):.2f}s" if m.side[r].latencies else "") for r in ROLES)
    return f"{res}. {sides}"


# ----------------------------------------------------------------------------- modes


async def live_mode(args):
    game, X, Y, start = setup(args)
    rng = np.random.default_rng(args.seed)
    players = build_players(args, game, X, Y, live_ok=True, overrides=parse_latency_overrides(args.latency))
    async with players["pursuer"], players["evader"]:
        # One throwaway decision per API player before the clock starts, so opening the connection
        # isn't charged to its first move (it was costing the LLM ~1 s, i.e. the whole game).
        api_players = [r for r in ROLES if not isinstance(players[r], TablePlayer)]
        if api_players:
            with console.status("warming up API connections..."):
                await asyncio.gather(*(players[r].decide(game, start(rng), r, rng) for r in api_players))
        for g in range(1, args.games + 1):
            m = Match(game, start(rng), {r: players[r].label for r in ROLES}, args.time_limit)
            m.started = time.monotonic()
            title = f"{args.map}  ·  real time  ·  game {g}/{args.games}"
            with Live(render(m, game, 0.0, title, players), console=console, auto_refresh=False) as live:
                game_task = asyncio.create_task(run_live(game, m, players, rng))
                while not game_task.done():
                    live.update(render(m, game, time.monotonic() - m.started, title, players), refresh=True)
                    await asyncio.sleep(0.05)
                await game_task
                live.update(render(m, game, m.t_end, title, players), refresh=True)
            console.print("\n" + summary_line(m))
            if g < args.games:
                await asyncio.sleep(2)


def batch(game, start, players, args, rng) -> dict:
    caught, t_caught, length, dec, stale = 0, [], [], {r: [] for r in ROLES}, {r: [] for r in ROLES}
    for _ in range(args.games):
        m = simulate(game, start(rng), players, args.time_limit, rng)
        caught += m.result == "caught"
        if m.result == "caught":
            t_caught.append(m.t_end)
        length.append(m.t_end)
        for r in ROLES:
            dec[r].append(m.side[r].decisions)
            stale[r] += m.side[r].stale
    return {"capture_rate": caught / args.games,
            "median_capture_s": float(np.median(t_caught)) if t_caught else float("nan"),
            "mean_game_s": float(np.mean(length)),
            "decisions": {r: float(np.mean(dec[r])) for r in ROLES},
            "stale": {r: float(np.mean(stale[r])) if stale[r] else float("nan") for r in ROLES}}


def sim_mode(args):
    game, X, Y, start = setup(args)
    rng = np.random.default_rng(args.seed)
    overrides = parse_latency_overrides(args.latency)
    players = build_players(args, game, X, Y, live_ok=False, overrides=overrides)
    head = (f"{args.map}: pursuer {players['pursuer'].label} [{players['pursuer'].latency_desc}] vs "
            f"evader {players['evader'].label} [{players['evader'].latency_desc}], {args.time_limit:g}s limit, "
            f"{args.games} games")

    if args.watch:
        m = simulate(game, start(rng), players, args.time_limit, rng)
        playback(m, game, start, players, args)
        console.print("\n" + summary_line(m))
        return

    if not args.sweep:
        r = batch(game, start, players, args, rng)
        console.print(head)
        console.print(f"  caught {r['capture_rate']:.0%} of games, median time to capture {r['median_capture_s']:.1f}s, "
                      f"mean game {r['mean_game_s']:.1f}s")
        for role in ROLES:
            console.print(f"  {role}: {r['decisions'][role]:.0f} decisions per game, "
                          f"{r['stale'][role]:.1f} opponent moves per decision")
        return

    role, _, values = args.sweep.partition("=")
    if role not in ROLES or not values:
        sys.exit("--sweep takes ROLE=S1,S2,..., e.g. evader=0.1,0.5,2")
    console.print(head.replace(f"[{players[role].latency_desc}]", "[swept]"))
    t = Table(show_edge=False, header_style="bold")
    for col in (f"{role} latency", "caught", "median capture", "mean game",
                "pursuer decisions", "evader decisions"):
        t.add_column(col, justify="right")
    for sec in [float(v) for v in values.split(",")]:
        swept = dict(players)
        swept[role] = make_table_player(getattr(args, role), game, args.map, role, X, Y, args.local_latency, sec)
        r = batch(game, start, swept, args, rng)
        t.add_row(f"{sec:g}s", f"{r['capture_rate']:.0%}", f"{r['median_capture_s']:.1f}s", f"{r['mean_game_s']:.1f}s",
                  f"{r['decisions']['pursuer']:.0f}", f"{r['decisions']['evader']:.0f}")
    console.print(t)


def playback(m_done: Match, game, start, players, args):
    """Replay a simulated game's events at real speed (or --speed x)."""
    m = Match(game, m_done.start_k, {r: players[r].label for r in ROLES}, args.time_limit)
    title = f"{args.map}  ·  simulated real time  ·  {args.speed:g}x"
    groups = {}
    for ev in m_done.events:
        groups.setdefault(ev["t"], []).append(ev)
    t0 = time.monotonic()
    with Live(render(m, game, 0.0, title, players), console=console, auto_refresh=False) as live:
        for t, evs in sorted(groups.items()):
            while (now := (time.monotonic() - t0) * args.speed) < t:
                live.update(render(m, game, now, title, players), refresh=True)
                time.sleep(min(0.05, (t - now) / args.speed))
            m.apply({ev["role"]: (ev["action"], ev["latency"], ev["stale"]) for ev in evs}, t)
            for ev in evs:
                m.side[ev["role"]].thinking_since = t
            live.update(render(m, game, t, title, players), refresh=True)
        if m_done.result == "time":
            while (now := (time.monotonic() - t0) * args.speed) < args.time_limit:
                live.update(render(m, game, now, title, players), refresh=True)
                time.sleep(0.05)
        m.result, m.t_end = m_done.result, m_done.t_end
        live.update(render(m, game, m.t_end, title, players), refresh=True)


async def probe_mode(args):
    game = load_game(args)
    rng = np.random.default_rng(args.seed)
    backends = [JevLive()] if args.jev else []
    backends += [ChatLLMLive(args.llm_provider, model, args.llm_base_url, args.max_tokens, args.reasoning_effort)
                 for model in args.models or []]
    if not backends:
        sys.exit("nothing to probe: pass --jev and/or --models")
    states = [(random_state(game, rng), ROLES[i % 2]) for i in range(args.n)]
    t = Table(show_edge=False, header_style="bold")
    for col in ("backend", "median", "p10", "p90", "valid replies", "example reply"):
        t.add_column(col, justify="left" if col in ("backend", "example reply") else "right")
    for b in backends:
        lats, valid, example = [], 0, ""
        async with b:
            for i, (k, role) in enumerate(states):  # one at a time, like a player in a game
                try:
                    _, info = await b.decide(game, k, role, rng)
                except Exception as ex:  # noqa: BLE001
                    console.print(f"  {b.label}: {type(ex).__name__}: {str(ex)[:120]}")
                    continue
                lats.append(info["latency"])
                valid += "error" not in info
                example = example or info.get("reply", "")
        if lats:
            t.add_row(b.label, f"{np.median(lats):.2f}s", f"{np.percentile(lats, 10):.2f}s",
                      f"{np.percentile(lats, 90):.2f}s", f"{valid}/{len(lats)}", repr(example) if example else "")
    console.print(f"{args.n} sequential decisions each on {args.map}")
    console.print(t)


# ----------------------------------------------------------------------------- CLI


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--map", choices=list(MAPS), default="5x5_pillars")
    common.add_argument("--size", type=int, default=None,
                        help="play on an N x N map of --layout instead (live players only, no solver)")
    common.add_argument("--layout", choices=list(LAYOUTS), default="pillars",
                        help="map family for --size: pillars (open), rooms (3x3 rooms with doors), maze (braided, "
                             "fixed per size), mazes (one per --variant)")
    common.add_argument("--variant", type=int, default=0, help="which maze for --layout mazes")
    common.add_argument("--seed", type=int, default=None)
    common.add_argument("--llm-provider", choices=list(PROVIDERS), default="openai")
    common.add_argument("--llm-model", default="gpt-5.4-mini")
    common.add_argument("--llm-base-url", default=None, help="override the provider's endpoint")
    common.add_argument("--max-tokens", type=int, default=None, help="cap on the LLM reply (max_completion_tokens)")
    common.add_argument("--reasoning-effort", default=None, help="passed through for reasoning models, e.g. minimal")
    game_args = argparse.ArgumentParser(add_help=False)
    game_args.add_argument("--pursuer", default="jev")
    game_args.add_argument("--evader", default="minimax")
    game_args.add_argument("--time-limit", type=float, default=60.0, help="seconds")
    game_args.add_argument("--games", type=int, default=1)
    game_args.add_argument("--random-start", action="store_true")
    game_args.add_argument("--local-latency", type=float, default=0.12,
                           help="think time for minimax/greedy/random (default: Jev's median, 0.12s)")
    game_args.add_argument("--latency", action="append", metavar="ROLE=SEC",
                           help="fixed latency for one side's table player, e.g. evader=0.5")

    sub.add_parser("live", parents=[common, game_args], help="play in real time with a terminal view")
    sim = sub.add_parser("sim", parents=[common, game_args], help="offline simulation from saved answers")
    sim.add_argument("--sweep", metavar="ROLE=S1,S2,...", help="vary one side's latency, e.g. evader=0.1,0.5,2")
    sim.add_argument("--watch", action="store_true", help="play one simulated game back in the terminal")
    sim.add_argument("--speed", type=float, default=1.0, help="playback speed for --watch")
    probe = sub.add_parser("probe", parents=[common], help="measure decision latency on the game prompt")
    probe.add_argument("--models", nargs="+", help="LLM model names at --llm-provider")
    probe.add_argument("--jev", action="store_true", help="include Jev")
    probe.add_argument("--n", type=int, default=15)
    args = ap.parse_args()

    if args.mode in ("live", "sim"):
        valid = LIVE_PLAYERS + TABLE_PLAYERS + CONTROL_PLAYERS
        for role in ROLES:
            if getattr(args, role) not in valid:
                sys.exit(f"--{role} must be one of {', '.join(valid)}")
        if args.mode == "sim" and args.games == 1 and not args.watch:
            args.games = 500
    try:
        if args.mode == "live":
            asyncio.run(live_mode(args))
        elif args.mode == "sim":
            sim_mode(args)
        else:
            asyncio.run(probe_mode(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
