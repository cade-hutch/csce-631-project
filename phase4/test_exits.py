"""Offline checks for the exit game.   python test_exits.py"""

import numpy as np

from exit_game import CAUGHT, ESCAPED, ExitGame, escape_stats, outcome_probs, start_state
from solver_exits import exploitability, requires_mixing, shapley

# evader between two exits, pursuer just below it: a penalty kick
KICK = """
X.X
...
...
"""
SMALL = """
X...X
.#.#.
.....
"""


def test_rules():
    g = ExitGame(KICK)
    k = g.state_of((1, 1), (0, 1))
    P, E = g.actions["pursuer"], g.actions["evader"]
    assert g.nxt[k, P.index("up-left"), E.index("left")] == CAUGHT          # capture beats escape
    assert g.nxt[k, P.index("stay"), E.index("left")] == ESCAPED
    assert g.nxt[k, P.index("up"), E.index("left")] == ESCAPED              # not a swap
    assert g.nxt[k, P.index("up"), E.index("down")] == CAUGHT               # swap
    assert g.nxt[k, P.index("up"), E.index("stay")] == CAUGHT
    exits = {g.cells.index((0, 0)), g.cells.index((0, 2))}
    assert all(e not in exits and p != e for p, e in g.states)               # evader never on an exit
    assert any(p in exits for p, _ in g.states)                              # pursuer may be


def test_penalty_kick_mixes():
    g = ExitGame(KICK)
    V, X, Y, _ = shapley(g)
    k = g.state_of((1, 1), (0, 1))
    req = requires_mixing(V, g.q_values(V))
    assert req["pursuer"][k] and req["evader"][k]
    assert 0.3 < V[k] < 0.7, V[k]
    left, right = g.actions["pursuer"].index("up-left"), g.actions["pursuer"].index("up-right")
    assert abs(X[k, left] - X[k, right]) < 1e-6 and X[k, left] > 0.2


def test_solver_both_payoffs():
    for payoff in ("escape", "capture-or-escape"):
        g = ExitGame(SMALL, payoff=payoff)
        V, X, Y, _ = shapley(g)
        V_other, *_ = shapley(g, v0=1.0 - g.v0)                              # start doesn't matter
        assert np.abs(V - V_other).max() < 1e-5
        assert exploitability(g, V, X, "pursuer").max() < 1e-6
        assert exploitability(g, V, Y, "evader").max() < 1e-6


def test_escape_stats_matches_sampling():
    g = ExitGame(SMALL)
    V, X, Y, _ = shapley(g)
    esc_all, cau_all = outcome_probs(g, X, Y, horizon=30)
    st = start_state(g, min_gap=2)
    rng = np.random.default_rng(0)
    for s0 in (st, int(np.argmin(np.abs(esc_all - 0.5)))):  # also a state with an uncertain outcome
        esc, cau, length = escape_stats(g, X, Y, s0, horizon=30)
        assert abs(esc - esc_all[s0]) < 1e-9 and abs(cau - cau_all[s0]) < 1e-9
        n, e_n, c_n, steps = 20000, 0, 0, 0
        for _ in range(n):
            s = s0
            for _t in range(30):
                steps += 1
                a = rng.choice(X.shape[1], p=X[s])
                b = rng.choice(Y.shape[1], p=Y[s])
                nx = g.nxt[s, a, b]
                if nx == CAUGHT:
                    c_n += 1
                    break
                if nx == ESCAPED:
                    e_n += 1
                    break
                s = nx
        assert abs(esc - e_n / n) < 0.015 and abs(cau - c_n / n) < 0.015, (esc, e_n / n, cau, c_n / n)
        assert abs(length - steps / n) < 0.3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
