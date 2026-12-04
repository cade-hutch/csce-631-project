"""Shapley value iteration for ExitGame.

A copy of solver.shapley with two changes, so solver.py stays untouched: Q comes from game.q_values
(the original writes the capture-only payoff inline), and V starts at game.v0, the value of the game
never ending (1 under the "escape" payoff). That only affects speed: under "escape", states the pursuer
can hold forever have V = 1, which iteration from 0 approaches geometrically (100-200 sweeps); from 1
they're already right (~10 sweeps). Same answer either way (checked).
Everything else in solver.py goes through game.q_values and is re-exported from here.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solver import best_response, exploitability, requires_mixing, solve_matrix_game  # noqa: E402,F401


def shapley(game, tol: float = 1e-7, max_sweeps: int = 5000, v0: float | None = None):
    """Returns V* (pursuer's value per state), minimax pursuer policy X, minimax evader policy Y, sweeps."""
    S = len(game.states)
    V = np.full(S, game.v0 if v0 is None else v0)
    for sweep in range(1, max_sweeps + 1):
        delta = 0.0
        for s in range(S):  # Gauss-Seidel
            v, _ = solve_matrix_game(game.q_values(V, s))
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            break
    Q = game.q_values(V)
    X = np.array([solve_matrix_game(Q[s])[1] for s in range(S)])
    Y = np.array([solve_matrix_game(-Q[s].T)[1] for s in range(S)])
    return V, X, Y, sweep
