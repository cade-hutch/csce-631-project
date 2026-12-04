"""Exact equilibrium (Shapley value iteration), best response, exploitability, capture stats."""

import numpy as np
from scipy.optimize import linprog

from game import Game


def solve_matrix_game(A: np.ndarray) -> tuple[float, np.ndarray]:
    """Zero-sum matrix game where the row player maximizes x^T A y. Returns (value, row strategy x).
    For the column player's strategy, call it on -A.T."""
    m, n = A.shape
    # pure saddle point: no LP needed
    row_mins = A.min(1)
    if A.max(0).min() - row_mins.max() < 1e-12:
        x = np.zeros(m)
        x[row_mins.argmax()] = 1.0
        return float(row_mins.max()), x
    # variables [x_1..x_m, v]: maximize v  s.t.  sum_i x_i A[i, j] >= v for every column j, sum x = 1
    res = linprog(
        c=np.r_[np.zeros(m), -1.0],
        A_ub=np.c_[-A.T, np.ones(n)], b_ub=np.zeros(n),
        A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0],
        bounds=[(0, None)] * m + [(None, None)], method="highs",
    )
    assert res.status == 0, res.message
    x = np.clip(res.x[:m], 0, None)
    return float(res.x[m]), x / x.sum()


def shapley(game: Game, tol: float = 1e-7, max_sweeps: int = 5000):
    """Shapley value iteration: V(s) <- value of the matrix game Q_s(V), until V stops changing.
    Returns V* (pursuer's equilibrium value per state), minimax pursuer policy X, minimax evader policy Y."""
    S = len(game.states)
    V = np.zeros(S)
    for sweep in range(1, max_sweeps + 1):
        delta = 0.0
        for s in range(S):  # Gauss-Seidel: each update uses the newest values
            Qs = np.where(game.captured[s], 1.0, game.gamma * V[np.maximum(game.nxt[s], 0)])
            v, _ = solve_matrix_game(Qs)
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < tol:
            break
    Q = game.q_values(V)
    X = np.array([solve_matrix_game(Q[s])[1] for s in range(S)])
    Y = np.array([solve_matrix_game(-Q[s].T)[1] for s in range(S)])
    return V, X, Y, sweep


def requires_mixing(V: np.ndarray, Q: np.ndarray, tol: float = 1e-6) -> dict:
    """Per role: states where no single move guarantees the value V*(s), so every equilibrium
    strategy there is mixed. Equilibrium strategies needn't be unique, so this is used instead of
    asking whether the LP's particular minimax strategy happens to be pure."""
    return {"pursuer": V - Q.min(2).max(1) > tol,   # best pure security level falls short of V*
            "evader": Q.max(1).min(1) - V > tol}


def best_response(game: Game, opponent: np.ndarray, role: str, tol: float = 1e-10) -> np.ndarray:
    """Value per state when `role` best-responds to a fixed opponent policy (an ordinary MDP)."""
    V = np.zeros(len(game.states))
    while True:
        Q = game.q_values(V)
        if role == "pursuer":  # opponent is the evader policy, pursuer maximizes
            V_new = np.einsum("sab,sb->sa", Q, opponent).max(1)
        else:                  # opponent is the pursuer policy, evader minimizes
            V_new = np.einsum("sab,sa->sb", Q, opponent).min(1)
        if np.abs(V_new - V).max() < tol:
            return V_new
        V = V_new


def exploitability(game: Game, V_star: np.ndarray, policy: np.ndarray, role: str) -> np.ndarray:
    """Per state: how much a best-responding opponent gains over the game value (>= 0; 0 = unexploitable)."""
    if role == "pursuer":
        return V_star - best_response(game, policy, "evader")
    return best_response(game, policy, "pursuer") - V_star


def capture_stats(game: Game, X: np.ndarray, Y: np.ndarray, start: int, horizon: int = 30):
    """Exact (no sampling) capture probability within `horizon` steps, and expected episode
    length in steps (= capture time, counted as `horizon` if never caught)."""
    S = len(game.states)
    joint = X[:, :, None] * Y[:, None, :]              # P(a, b | s)
    p_capture = (joint * game.captured).sum((1, 2))   # P(capture this step | s)
    T = np.zeros((S, S))                               # P(s' | s), no capture
    s, a, b = np.nonzero(~game.captured)
    np.add.at(T, (s, game.nxt[s, a, b]), joint[s, a, b])

    d = np.zeros(S)
    d[start] = 1.0                                     # distribution over not-yet-captured states
    caught = length = 0.0
    for _ in range(horizon):
        length += d.sum()
        caught += d @ p_capture
        d = d @ T
    return caught, length
