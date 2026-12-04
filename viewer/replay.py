"""Watch games play out in the terminal, from saved answers (no API calls).

    python replay.py                                        # LLM pursuer vs Jev evader on 5x5
    python replay.py --map 7x7_ring --pursuer minimax --evader jev --games 5
    python replay.py --pursuer jev-argmax --evader greedy --delay 0.3 --random-start

Players: minimax, jev, llm, jev-argmax, llm-argmax, greedy, random.
Each turn both players draw a move from their strategy for the current position at the same time:
the same game the solver scores. The side panel shows the strategy each player drew from next to the
equilibrium's, with the move it played highlighted.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "phase2"), str(ROOT / "phase3")]
from agents import JevPlayer, LLMPlayer, cache_key, cache_path, load_cache, policy_from_cache  # noqa: E402
from evaluate import one_step_loss  # noqa: E402
from game import Game, greedy_policy, random_policy  # noqa: E402
from maps import MAPS, start_cells  # noqa: E402
from solver import capture_stats, shapley  # noqa: E402

RESULTS = ROOT / "phase3" / "results"
PLAYERS = ["minimax", "jev", "llm", "jev-argmax", "llm-argmax", "greedy", "random"]
CELL_W, CELL_H = 6, 3
STYLE = {"wall": "on grey30", "open": "grey35", "P": "bold white on red3", "E": "bold white on dodger_blue2",
         "X": "bold black on yellow", "p_trail": "red3", "e_trail": "dodger_blue2"}


def load_policy(game: Game, map_name: str, name: str, role: str, X, Y) -> np.ndarray:
    if name == "minimax":
        return X if role == "pursuer" else Y
    if name == "greedy":
        return greedy_policy(game, role)
    if name == "random":
        return random_policy(game, role)
    base = name.removesuffix("-argmax")
    player = JevPlayer() if base == "jev" else LLMPlayer()
    cache = load_cache(cache_path(RESULTS, player, map_name))
    missing = sum(cache_key(game, k, role) not in cache for k in range(len(game.states)))
    if missing:
        sys.exit(f"{base} is missing {missing} {role} answers on {map_name} (run phase3/run_maps.py to fill them in)")
    return policy_from_cache(game, cache, role, argmax=name.endswith("-argmax"))


def render_board(game: Game, pc, ec, trail_p, trail_e, caught: bool) -> Text:
    """Each cell is CELL_W x CELL_H characters; the label sits in the middle line."""
    out = Text(no_wrap=True)
    for r, row in enumerate(game.grid):
        for line in range(CELL_H):
            for c, ch in enumerate(row):
                cell, mid = (r, c), line == CELL_H // 2
                if ch == "#":
                    out.append(" " * CELL_W, STYLE["wall"])
                elif caught and cell == pc == ec:
                    out.append(("X" if mid else "").center(CELL_W), STYLE["X"])
                elif cell == pc:
                    out.append(("P" if mid else "").center(CELL_W), STYLE["P"])
                elif cell == ec:
                    out.append(("E" if mid else "").center(CELL_W), STYLE["E"])
                elif cell in trail_p:
                    out.append(("•" if mid else "").center(CELL_W), STYLE["p_trail"])
                elif cell in trail_e:
                    out.append(("•" if mid else "").center(CELL_W), STYLE["e_trail"])
                else:
                    out.append(("·" if mid else "").center(CELL_W), STYLE["open"])
            out.append("\n")
    out.rstrip()
    return out


def strategy_table(names, probs, minimax, played, color) -> Table:
    """Moves either strategy uses, with the player's probability as a bar and the equilibrium's beside it."""
    t = Table.grid(padding=(0, 1))
    t.add_column(width=10)
    t.add_column(width=10)
    t.add_column(justify="right", width=4)
    t.add_column(justify="right", width=8)
    t.add_row(Text("move", "dim"), "", Text("this", "dim"), Text("minimax", "dim"))
    for i, name in enumerate(names):
        if probs[i] < 0.005 and minimax[i] < 0.005:
            continue
        bar = Text("█" * round(probs[i] * 10) + "░" * (10 - round(probs[i] * 10)), color)
        label = Text(("▶ " if i == played else "  ") + name, "bold" if i == played else "")
        t.add_row(label, bar, f"{probs[i]:.2f}", f"{minimax[i]:.2f}")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", choices=list(MAPS), default="5x5_pillars")
    ap.add_argument("--pursuer", choices=PLAYERS, default="llm")
    ap.add_argument("--evader", choices=PLAYERS, default="jev")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.7, help="seconds per turn")
    ap.add_argument("--horizon", type=int, default=30, help="turns before the evader counts as escaped")
    ap.add_argument("--random-start", action="store_true", help="start each game from a random position")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    console = Console()
    with console.status(f"solving {args.map}..."):
        game = Game(MAPS[args.map])
        V, X, Y, _ = shapley(game)
    Q = game.q_values(V)
    pi_p = load_policy(game, args.map, args.pursuer, "pursuer", X, Y)
    pi_e = load_policy(game, args.map, args.evader, "evader", X, Y)
    loss_p = one_step_loss(game, V, Q, pi_p, "pursuer")
    loss_e = one_step_loss(game, V, Q, pi_e, "evader")
    corner_start = game.state_of(*start_cells(game))
    exp_cap, exp_steps = capture_stats(game, pi_p, pi_e, corner_start, args.horizon)
    rng = np.random.default_rng(args.seed)
    tally = {"caught": 0, "escaped": 0, "steps": []}

    def frame(g, step, k, pc, ec, trail_p, trail_e, last, result):
        board = Panel(render_board(game, pc, ec, trail_p, trail_e, result == "caught" and pc == ec),
                      title=f"{args.map}  ·  game {g}/{args.games}", border_style="grey50", expand=False)
        header = Text.assemble(
            ("pursuer ", "dim"), (args.pursuer, "bold red3"), ("   vs   ", "dim"),
            ("evader ", "dim"), (args.evader, "bold dodger_blue2"),
            (f"\nturn {step}/{args.horizon}", "bold"),
            (f"   V*(here) = {V[k]:.2f}" if k is not None else "", "dim"),
            (f"\nexpected from the corners: {exp_cap:.0%} caught, {exp_steps:.1f} turns", "dim"))
        parts = [header, Text("")]
        if last is None:
            parts.append(Text("strategies at the start (no move yet)", "dim"))
            src, a, b = k, None, None
        else:
            src, a, b = last
        parts += [Text.assemble(("Pursuer ", "bold red3"), (f"({args.pursuer})", "red3"),
                                (f"   one-step loss {loss_p[src]:.3f}", "dim")),
                  strategy_table(game.actions["pursuer"], pi_p[src], X[src], a, "red3"), Text(""),
                  Text.assemble(("Evader ", "bold dodger_blue2"), (f"({args.evader})", "dodger_blue2"),
                                (f"   one-step loss {loss_e[src]:.3f}", "dim")),
                  strategy_table(game.actions["evader"], pi_e[src], Y[src], b, "dodger_blue2")]
        if result:
            msg = {"caught": f"CAUGHT on turn {step}", "swap": f"CAUGHT on turn {step} (swapped cells)",
                   "escaped": f"ESCAPED: survived {args.horizon} turns"}[result]
            parts += [Text(""), Text(msg, "bold yellow" if result != "escaped" else "bold green")]
        done = tally["caught"] + tally["escaped"]
        if done:
            parts.append(Text(f"so far: {tally['caught']} caught, {tally['escaped']} escaped"
                              f" (mean turns {np.mean(tally['steps']):.1f})", "dim"))
        grid = Table.grid(padding=(0, 2))
        grid.add_row(board, Group(*parts))
        return grid

    try:
        with Live(console=console, refresh_per_second=20, auto_refresh=False) as live:
            for g in range(1, args.games + 1):
                k = int(rng.integers(len(game.states))) if args.random_start else corner_start
                p, e = game.states[k]
                trail_p, trail_e = [], []
                live.update(frame(g, 0, k, game.cells[p], game.cells[e], trail_p, trail_e, None, None), refresh=True)
                time.sleep(args.delay)
                result, step = None, 0
                while result is None:
                    step += 1
                    a = rng.choice(len(game.actions["pursuer"]), p=pi_p[k])
                    b = rng.choice(len(game.actions["evader"]), p=pi_e[k])
                    p2, e2 = int(game.move["pursuer"][p, a]), int(game.move["evader"][e, b])
                    trail_p, trail_e = ([game.cells[p]] + trail_p)[:4], ([game.cells[e]] + trail_e)[:4]
                    src, nxt = k, game.nxt[k, a, b]
                    if nxt < 0:
                        result = "caught" if p2 == e2 else "swap"
                        tally["caught"] += 1
                    elif step >= args.horizon:
                        result = "escaped"
                        tally["escaped"] += 1
                    if result:
                        tally["steps"].append(step)
                    else:
                        k = int(nxt)
                    p, e = p2, e2
                    live.update(frame(g, step, None if result else k, game.cells[p], game.cells[e],
                                      trail_p, trail_e, (src, a, b), result), refresh=True)
                    time.sleep(args.delay * (3 if result else 1))
    except KeyboardInterrupt:
        pass
    n = tally["caught"] + tally["escaped"]
    if n:
        console.print(f"\n{args.pursuer} (pursuer) vs {args.evader} (evader) on {args.map}: {tally['caught']}/{n} caught, "
                      f"mean {np.mean(tally['steps']):.1f} turns. Exact expectation: {exp_cap:.0%} caught, "
                      f"{exp_steps:.1f} turns.")


if __name__ == "__main__":
    main()
