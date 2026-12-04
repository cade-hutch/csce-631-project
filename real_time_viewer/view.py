"""Watch the exit game (phase4: the evader tries to reach an exit, the pursuer guards) live in the
terminal. Every finished game is logged for analysis.

    python view.py --pursuer jev --evader llm                               # real time, 9x9_top
    python view.py --map 11x11_top --clock turns --pursuer minimax --evader jev
    python view.py --map 11x11_top --pursuer llm --evader jev --games 3

Clocks
  real    no turns: each player moves the moment it decides, then decides again (speed matters)
  turns   lock-step: both decide from the same position, moves applied together (the solver's game)
Players
  jev, jev-argmax, llm       live API (llm: --llm-model, default gpt-5.4-nano with reasoning none)
  minimax, greedy, random    policy tables from phase4 (wait --bot-latency per move)
  still, wander              controls: never move / random legal moves (wait --bot-latency per move)
Outcomes: escaped (evader wins), caught, or held (no escape by the limit; the pursuer wins).
The side panel shows each player's last move and probabilities, and the equilibrium for the current
position. Games are appended to results/games.jsonl.
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exit_engine import ROLES, ExitMatch, Recorded, run_live, run_turns  # noqa: E402
from exit_players import ALL_PLAYERS, API_PLAYERS, PROMPT_VERSION, Prompt, make_player  # noqa: E402

from exit_game import PAYOFFS, escape_stats, random_start, start_state  # noqa: E402  (phase4)
from exit_maps import MAPS, STARTS  # noqa: E402
from rt_players import PROVIDERS  # noqa: E402
from solutions import load_or_solve  # noqa: E402
from solver_exits import requires_mixing  # noqa: E402

RESULTS = HERE / "results"
COLOR = {"pursuer": "red3", "evader": "dodger_blue2"}
STYLE = {"wall": "on grey30", "open": "grey35", "exit": "bold black on green3", "P": "bold white on red3",
         "E": "bold white on dodger_blue2", "caught": "bold black on yellow", "escaped": "bold white on green4",
         "p_trail": "red3", "e_trail": "dodger_blue2"}
OUTCOME = {"escaped": "ESCAPED", "caught": "CAUGHT", "time": "HELD"}
console = Console()


# ----------------------------------------------------------------------------- display


def render_board(game, m: ExitMatch) -> Text:
    n = max(len(game.grid), len(game.grid[0]))
    w, h = (5, 3) if n <= 9 else (4, 2)
    mid = (h - 1) // 2
    P, E = m.side["pursuer"], m.side["evader"]
    pc, ec = game.cells[P.pos], game.cells[E.pos]
    out = Text(no_wrap=True)
    for r, row in enumerate(game.grid):
        for line in range(h):
            for c, ch in enumerate(row):
                cell = (r, c)

                def put(label, style):
                    out.append((label if line == mid else "").center(w), style)

                if ch == "#":
                    out.append(" " * w, STYLE["wall"])
                elif cell == pc and m.result == "caught":
                    put("✕", STYLE["caught"])
                elif cell == pc:
                    put("P", STYLE["P"])
                elif cell == ec:
                    put("E", STYLE["escaped" if m.result == "escaped" else "E"])
                elif ch == "X":
                    put("X", STYLE["exit"])
                elif cell in P.trail:
                    put("•", STYLE["p_trail"])
                elif cell in E.trail:
                    put("•", STYLE["e_trail"])
                else:
                    put("·", STYLE["open"])
            out.append("\n")
    out.rstrip()
    return out


def top_moves(probs: dict | None, n: int = 3) -> str:
    if not probs:
        return "-"
    items = sorted(probs.items(), key=lambda kv: -kv[1])[:n]
    return "  ".join(f"{name} {p:.2f}" for name, p in items if p > 0.005)


def render(m: ExitMatch, game, now: float, title: str, players: dict, eq: dict, args):
    board = Panel(render_board(game, m), title=title, border_style="grey50", expand=False)
    clock = (f"turn {m.turn} / {args.turn_limit}" if args.clock == "turns"
             else f"t = {min(now, args.time_limit):5.1f} s / {args.time_limit:g} s")
    parts = [Text(clock, "bold"), Text("")]
    last = {r: next((e for e in reversed(m.log) if e["role"] == r), None) for r in ROLES}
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
        lats = [x for x in s.latencies if x == x]
        t.add_row("median latency", f"{np.median(lats):.2f}s" if lats else "-")
        if args.clock == "real":
            t.add_row("opp. moves per decision", f"{np.mean(s.stale):.1f}" if s.stale else "-")
        t.add_row("last move", s.last_move or "-")
        t.add_row("its probabilities", top_moves(last[role] and last[role].get("probs")))
        if s.errors:
            t.add_row("errors", Text(f"{s.errors}  {s.last_error}", "yellow"))
        parts += [t, Text("")]

    if m.result is None:
        k = m.k()
        need = [r for r in ROLES if eq["mixed"][r][k]]
        parts.append(Text.assemble(("Equilibrium here", "bold"),
                                   (f"   V* {eq['V'][k]:.2f}" + (f"   must mix: {', '.join(need)}" if need else
                                                                  "   (pure)"), "dim")))
        g = Table.grid(padding=(0, 2))
        g.add_column(style="dim")
        g.add_column()
        for role, pol in (("pursuer", eq["X"]), ("evader", eq["Y"])):
            names = game.actions[role]
            g.add_row(role, top_moves({names[i]: p for i, p in enumerate(pol[k])}))
        parts.append(g)
    else:
        parts.append(Text(result_text(m, args), "bold " + ("green" if m.result == "escaped" else "yellow")))
    grid = Table.grid(padding=(0, 2))
    grid.add_row(board, Group(*parts))
    return grid


def result_text(m: ExitMatch, args) -> str:
    when = f"turn {m.turn}" if args.clock == "turns" else f"{m.t_end:.1f} s"
    if m.result == "time":
        limit = f"{args.turn_limit} turns" if args.clock == "turns" else f"{args.time_limit:g} s"
        return f"HELD: no escape in {limit}"
    return f"{OUTCOME[m.result]} at {when}"


# ----------------------------------------------------------------------------- games


def game_record(args, m: ExitMatch, eq: dict, start_k: int, game) -> dict:
    p, e = game.states[start_k]
    sides = {}
    for r in ROLES:
        s = m.side[r]
        lats = [x for x in s.latencies if x == x]
        sides[r] = {"spec": getattr(args, r), "label": s.label, "decisions": s.decisions,
                    "median_latency": float(np.median(lats)) if lats else None,
                    "errors": s.errors, "last_error": s.last_error}
    return {
        "when": datetime.now().isoformat(timespec="seconds"), "map": args.map, "layout": game.grid, "clock": args.clock,
        "payoff": args.payoff, "pursuer_moves": args.pursuer_moves,
        "limit": args.turn_limit if args.clock == "turns" else args.time_limit,
        "llm": {"provider": args.llm_provider, "model": args.llm_model, "reasoning_effort": args.reasoning_effort,
                "output": args.llm_output} if "llm" in (args.pursuer, args.evader) else None,
        "prompt": {"version": PROMPT_VERSION, "memory": args.memory, "hints": args.hints,
                   "distances": args.distances},
        "bot_latency": args.bot_latency, "start": {"pursuer": game.cells[p], "evader": game.cells[e]},
        "start_kind": args.start, "equilibrium_start": {"V": float(eq["V"][start_k]),
                                                         "escape_30_steps": eq["escape_start"]},
        "result": m.result, "t_end": m.t_end, "turns": m.turn if args.clock == "turns" else None,
        "sides": sides, "decisions_log": m.log,
    }


async def play(args):
    with console.status(f"loading the equilibrium for {args.map}..."):
        game, V, X, Y, _ = load_or_solve(args.map, args.pursuer_moves, args.payoff)
    req = requires_mixing(V, game.q_values(V))
    eq = {"V": V, "X": X, "Y": Y, "mixed": req}
    rng = np.random.default_rng(args.seed)
    limit = f"{args.turn_limit} turns" if args.clock == "turns" else f"{args.time_limit:g} seconds"
    prompt = Prompt(args.clock, limit, args.memory, args.hints, args.distances)
    raw = {r: make_player(getattr(args, r), r, game, X, Y, prompt, args) for r in ROLES}
    fixed = start_state(game, STARTS[args.map])

    def next_start():
        return fixed if args.start == "fixed" else random_start(game, rng)

    tally = {"escaped": 0, "caught": 0, "time": 0}
    async with raw["pursuer"], raw["evader"]:
        api = [r for r in ROLES if getattr(args, r) in API_PLAYERS]
        if api:  # one throwaway decision each, so opening the connection isn't charged to the first move
            with console.status("warming up API connections..."):
                await asyncio.gather(*(raw[r].decide(game, fixed, r, rng) for r in api))
        for g in range(1, args.games + 1):
            k0 = next_start()
            eq["escape_start"] = float(escape_stats(game, X, Y, k0, 30)[0])
            m = ExitMatch(game, k0, {r: raw[r].label for r in ROLES}, args.time_limit, args.clock)
            prompt.match = m
            players = {r: Recorded(raw[r], m) for r in ROLES}
            title = (f"{args.map}  ·  {'turns' if args.clock == 'turns' else 'real time'}  ·  game {g}/{args.games}"
                     f"  ·  equilibrium: evader escapes {eq['escape_start']:.0%}"
                     + (f"  ·  memory {args.memory}" if args.memory else "") + ("  ·  hints" if args.hints else "")
                     + ("  ·  distances" if args.distances else ""))
            with Live(render(m, game, 0.0, title, players, eq, args), console=console, auto_refresh=False) as live:
                if args.clock == "turns":
                    task = asyncio.create_task(run_turns(game, m, players, rng, args.turn_limit, args.turn_delay))
                else:
                    task = asyncio.create_task(run_live(game, m, players, rng))
                while not task.done():
                    live.update(render(m, game, time.monotonic() - m.started, title, players, eq, args), refresh=True)
                    await asyncio.sleep(0.05)
                await task
                live.update(render(m, game, m.t_end, title, players, eq, args), refresh=True)
            tally[m.result] += 1
            sides = "; ".join(f"{r} {m.side[r].label}: {m.side[r].decisions} moves" for r in ROLES)
            console.print(f"\n{result_text(m, args)}.  {sides}")
            if not args.no_save:
                RESULTS.mkdir(exist_ok=True)
                with (RESULTS / "games.jsonl").open("a") as f:
                    f.write(json.dumps(game_record(args, m, eq, k0, game)) + "\n")
            if g < args.games:
                await asyncio.sleep(2)
    if args.games > 1:
        console.print(f"\n{args.games} games: escaped {tally['escaped']}, caught {tally['caught']}, held {tally['time']}")
    if not args.no_save:
        console.print(f"logged to {RESULTS / 'games.jsonl'}", style="dim")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", choices=list(MAPS), default="9x9_top")
    ap.add_argument("--clock", choices=["real", "turns"], default="real")
    ap.add_argument("--pursuer", choices=ALL_PLAYERS, default="jev")
    ap.add_argument("--evader", choices=ALL_PLAYERS, default="llm")
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--start", choices=["fixed", "random"], default="fixed",
                    help="fixed: the map's start (exit_maps.STARTS); random: any position 4+ moves apart")
    ap.add_argument("--time-limit", type=float, default=30.0, help="real clock: seconds")
    ap.add_argument("--turn-limit", type=int, default=40, help="turns clock")
    ap.add_argument("--turn-delay", type=float, default=0.6, help="turns clock: minimum seconds per turn, for watching")
    ap.add_argument("--bot-latency", type=float, default=0.12,
                    help="seconds per move for minimax/greedy/random/still/wander (default: about Jev's)")
    ap.add_argument("--payoff", choices=PAYOFFS, default="escape", help="for the equilibrium shown and minimax")
    ap.add_argument("--pursuer-moves", choices=["8", "4"], default="8")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--llm-provider", choices=list(PROVIDERS), default="openai")
    ap.add_argument("--llm-model", default="gpt-5.4-nano")
    ap.add_argument("--llm-base-url", default=None)
    ap.add_argument("--reasoning-effort", default="none", help="'default' to leave it unset")
    ap.add_argument("--llm-output", choices=["move", "probs"], default=None,
                    help="one move name, or a probability per move (default: move on the real clock, probs on turns)")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--memory", type=int, default=0,
                    help="Jev/LLM prompt: list both players' last N moves (default 0: none)")
    ap.add_argument("--hints", action="store_true",
                    help="Jev/LLM prompt: mark an exit the pursuer stands on, and moves onto or next to the opponent")
    ap.add_argument("--distances", action="store_true",
                    help="Jev/LLM prompt: give both players' fewest moves to each exit")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    args.llm_output = args.llm_output or ("probs" if args.clock == "turns" else "move")
    try:
        asyncio.run(play(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
