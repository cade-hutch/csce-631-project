"""Milestone 1: solve the 5x5 map exactly, then score minimax / greedy / random policies.

    python run.py
"""

import json
import time
from pathlib import Path

import numpy as np

from game import MAPS, Game, greedy_policy, random_policy
from solver import capture_stats, exploitability, requires_mixing, shapley

MAP = "5x5_pillars"
GAMMA = 0.95
PURSUER_MOVES = "8"  # "4" makes the game degenerate (V* = 0 everywhere), see README
HORIZON = 30
START = ((0, 0), (4, 4))  # pursuer top-left, evader bottom-right

game = Game(MAPS[MAP], gamma=GAMMA, pursuer_moves=PURSUER_MOVES)
start = game.state_of(*START)
print(f"map {MAP}: {len(game.cells)} open cells, {len(game.states)} states, gamma={GAMMA}, "
      f"pursuer {len(game.actions['pursuer'])} actions, evader {len(game.actions['evader'])}")
print("\n".join("  " + row for row in game.grid))

t0 = time.time()
V, X, Y, sweeps = shapley(game)
solve_s = time.time() - t0
print(f"\nShapley value iteration: {sweeps} sweeps, {solve_s:.1f}s")
print(f"game value from start: V* = {V[start]:.4f}  (mean over all states {V.mean():.4f})")
req = requires_mixing(V, game.q_values(V))
mixed = req["pursuer"] | req["evader"]
print(f"states where no single move guarantees the value (equilibrium must mix): {mixed.mean():.0%}")
fmt = lambda pi, role: ", ".join(f"{game.actions[role][i]} {p:.2f}" for i, p in enumerate(pi) if p > 1e-3)
print(f"minimax at start: pursuer [{fmt(X[start], 'pursuer')}]  evader [{fmt(Y[start], 'evader')}]")
k = np.flatnonzero(mixed)[np.argmax(V[mixed])]  # most interesting mixed state: highest value
(pc, ec) = (game.cells[i] for i in game.states[k])
print(f"example mixed state, pursuer {pc} evader {ec}, V*={V[k]:.3f}:\n"
      f"  pursuer [{fmt(X[k], 'pursuer')}]\n  evader  [{fmt(Y[k], 'evader')}]")

policies = {
    "pursuer": {"minimax": X, "greedy": greedy_policy(game, "pursuer"), "random": random_policy(game, "pursuer")},
    "evader": {"minimax": Y, "greedy": greedy_policy(game, "evader"), "random": random_policy(game, "evader")},
}

print("\nExploitability (value a best-responding opponent gains over V*; 0 = equilibrium)")
print(f"  {'policy':<18}{'from start':>12}{'mean':>10}{'max':>10}")
expl = {}
for role, pols in policies.items():
    for name, pi in pols.items():
        e = np.round(exploitability(game, V, pi, role), 6) + 0.0  # solver tolerance; avoids "-0.0000"
        expl[f"{role}/{name}"] = {"start": e[start], "mean": e.mean(), "max": e.max()}
        print(f"  {role + ' ' + name:<18}{e[start]:>12.4f}{e.mean():>10.4f}{e.max():>10.4f}")

print(f"\nMatchups from the start state ({HORIZON}-step episodes): capture rate / mean steps")
print(f"  {'pursuer \\ evader':<18}" + "".join(f"{n:>16}" for n in policies["evader"]))
matchups = {}
for pn, Xp in policies["pursuer"].items():
    row = f"  {pn:<18}"
    for en, Ye in policies["evader"].items():
        cap, steps = capture_stats(game, Xp, Ye, start, HORIZON)
        matchups[f"{pn}_vs_{en}"] = {"capture_rate": cap, "mean_steps": steps}
        row += f"{cap:>9.1%} /{steps:>5.1f}"
    print(row)

out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)
np.savez(out / f"{MAP}_minimax.npz", V=V, X=X, Y=Y, states=np.array(game.states), cells=np.array(game.cells))
summary = {
    "map": MAP, "grid": game.grid, "gamma": GAMMA, "horizon": HORIZON, "start": START,
    "pursuer_moves": PURSUER_MOVES, "mixed_state_fraction": mixed.mean(),
    "num_states": len(game.states), "sweeps": sweeps, "solve_seconds": solve_s,
    "value_start": V[start], "value_mean": V.mean(),
    "exploitability": expl, "matchups": matchups,
}
(out / f"{MAP}.json").write_text(json.dumps(summary, indent=2, default=float))
print(f"\nsaved results/{MAP}.json and results/{MAP}_minimax.npz")
