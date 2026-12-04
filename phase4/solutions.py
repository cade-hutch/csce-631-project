"""Solve a phase-4 map once and keep the equilibrium in results/, for the viewer and the reports."""

import time
from pathlib import Path

import numpy as np

from exit_game import ExitGame
from exit_maps import MAPS
from solver_exits import shapley

RESULTS = Path(__file__).resolve().parent / "results"


def solution_path(map_name: str, pursuer_moves: str, payoff: str) -> Path:
    return RESULTS / f"{map_name}_{pursuer_moves}_{payoff}.npz"


def load_or_solve(map_name: str, pursuer_moves: str = "8", payoff: str = "escape", gamma: float = 0.95):
    """(game, V, X, Y, info). Reuses a saved solution if it was made for the same layout and settings."""
    game = ExitGame(MAPS[map_name], gamma=gamma, pursuer_moves=pursuer_moves, payoff=payoff)
    path = solution_path(map_name, pursuer_moves, payoff)
    layout = "\n".join(game.grid)
    if path.exists():
        d = np.load(path)
        if str(d["layout"]) == layout and float(d["gamma"]) == gamma and len(d["V"]) == len(game.states):
            return game, d["V"], d["X"], d["Y"], {"sweeps": int(d["sweeps"]), "solve_s": float(d["solve_s"])}
    t0 = time.time()
    V, X, Y, sweeps = shapley(game)
    solve_s = time.time() - t0
    RESULTS.mkdir(exist_ok=True)
    np.savez(path, V=V, X=X, Y=Y, layout=layout, gamma=gamma, sweeps=sweeps, solve_s=solve_s)
    return game, V, X, Y, {"sweeps": sweeps, "solve_s": solve_s}
