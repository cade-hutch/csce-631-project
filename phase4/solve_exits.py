"""Solver-only check of the exit game (no API calls).

    python solve_exits.py                              # the viewer's maps: solve, save, print stats
    python solve_exits.py --scan                       # base maps x exit placements x pursuer moves
    python solve_exits.py --payoff capture-or-escape   # either, with the other payoff

The question: does adding exits create states where the equilibrium has to mix (no single move
guarantees the value)? That share is what makes Jev's / the LLM's probabilities testable as mixed
strategies. For comparison, the plain chase game has 7-18% on the study's maps.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from exit_game import PAYOFFS, ExitGame, escape_stats, greedy_policy, random_policy, start_state
from exit_maps import MAPS, SCAN_BASES, STARTS, scan_exits, with_exits
from solutions import RESULTS, load_or_solve
from solver_exits import exploitability, requires_mixing, shapley

HORIZON = 30


def mixed_share(game, V):
    req = requires_mixing(V, game.q_values(V))
    return (req["pursuer"] | req["evader"]).mean(), req["pursuer"].mean(), req["evader"].mean()


def maps_report(args, out):
    for name in MAPS:
        game, V, X, Y, info = load_or_solve(name, args.pursuer_moves, args.payoff)
        st = start_state(game, STARTS[name])
        p, e = game.states[st]
        mix, mix_p, mix_e = mixed_share(game, V)
        out(f"\n{name}  ({len(game.cells)} cells, {len(game.states)} states, {info['sweeps']} sweeps, "
            f"{info['solve_s']:.1f}s to solve)")
        out("\n".join("    " + row for row in game.grid))
        out(f"  start: pursuer {game.cells[p]}, evader {game.cells[e]}   V*(start) = {V[st]:.3f}   "
            f"mean V* = {V.mean():.3f}   (pursuer value: 1 = never escapes, {game.v_min:g} = escapes now)")
        out(f"  states that need mixing: {mix:.1%} (pursuer {mix_p:.1%}, evader {mix_e:.1%})")
        pol = {"minimax": {"pursuer": X, "evader": Y},
               "greedy": {r: greedy_policy(game, r) for r in ("pursuer", "evader")},
               "random": {r: random_policy(game, r) for r in ("pursuer", "evader")}}
        out(f"  exploitability (value units; at start / mean over states):")
        for n_, pols in pol.items():
            ep = np.round(exploitability(game, V, pols["pursuer"], "pursuer"), 6) + 0.0  # avoid "-0.000"
            ee = np.round(exploitability(game, V, pols["evader"], "evader"), 6) + 0.0
            out(f"    {n_:<8} pursuer {ep[st]:.3f} / {ep.mean():.3f}    evader {ee[st]:.3f} / {ee.mean():.3f}")
        out(f"  from the start, {HORIZON} steps: escaped / caught / still going")
        for pn, en in (("minimax", "minimax"), ("greedy", "minimax"), ("minimax", "greedy"), ("greedy", "greedy"),
                       ("minimax", "random")):
            esc, cau, _ = escape_stats(game, pol[pn]["pursuer"], pol[en]["evader"], st, HORIZON)
            out(f"    pursuer {pn:<8} vs evader {en:<8} {esc:6.1%} {cau:6.1%} {max(0.0, 1 - esc - cau):6.1%}")


def scan_report(args, out):
    out(f"{'map':<13}{'exits':<16}{'moves':>6}{'states':>8}{'meanV':>7}{'mixed':>7}"
        f"{'greedyP':>9}{'greedyE':>9}{'s':>6}")
    for bname, base in SCAN_BASES.items():
        n = len(base.strip().splitlines())
        for ename, cells in scan_exits(n).items():
            try:
                layout = with_exits(base, cells)
            except ValueError:
                continue
            for pm in ("8", "4"):
                game = ExitGame(layout, pursuer_moves=pm, payoff=args.payoff)
                t0 = time.time()
                V, X, Y, _ = shapley(game)
                dt = time.time() - t0
                gp = exploitability(game, V, greedy_policy(game, "pursuer"), "pursuer").mean()
                ge = exploitability(game, V, greedy_policy(game, "evader"), "evader").mean()
                out(f"{bname:<13}{ename:<16}{pm:>6}{len(game.states):>8}{V.mean():>7.2f}"
                    f"{mixed_share(game, V)[0]:>7.1%}{gp:>9.3f}{ge:>9.3f}{dt:>6.1f}")
    out("greedyP / greedyE: mean exploitability of the greedy pursuer / evader (value units)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", action="store_true", help="scan exit placements instead of the viewer maps")
    ap.add_argument("--payoff", choices=PAYOFFS, default="escape")
    ap.add_argument("--pursuer-moves", choices=["8", "4"], default="8", help="for the viewer maps")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    tag = "scan" if args.scan else f"maps_{args.pursuer_moves}"
    path = RESULTS / f"{tag}_{args.payoff}.txt"
    lines = []

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out(f"payoff: {args.payoff}, gamma 0.95")
    (scan_report if args.scan else maps_report)(args, out)
    path.write_text("\n".join(lines) + "\n")
    print(f"\nsaved {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


if __name__ == "__main__":
    sys.exit(main())
