"""Check the bound linking one-step loss to exploitability, for every policy on every map (no API calls).

    python check_bound.py

Claim: for a pursuer policy pi, with the evader's best response b(s) and one-step loss l(s),

    V*(s) - V_BR(s)  <=  L(s),   where   L(s) = l(s) + gamma * sum_a pi(a|s) [not captured] L(s'),

i.e. exploitability is at most the expected discounted sum of one-step losses along the play of pi
against its best response (and symmetrically for the evader). Proof sketch: V*(s) - V_BR(s) =
[V*(s) - E_a Q*(s, a, b(s))] + gamma E_a [V*(s') - V_BR(s')]; the bracket is <= l(s), then unroll.
So one-step loss = 0 in every state implies exploitability 0, and states with large one-step loss on
the best response's path are where the exploitability comes from.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "phase2"))
from agents import JevPlayer, LLMPlayer, cache_path, load_cache, policy_from_cache  # noqa: E402
from evaluate import ROLES  # noqa: E402
from game import Game, greedy_policy, random_policy  # noqa: E402
from maps import MAPS  # noqa: E402
from solver import best_response, shapley  # noqa: E402

GAMMA, PURSUER_MOVES = 0.95, "8"


def one_step_loss(V: np.ndarray, Q: np.ndarray, pi: np.ndarray, role: str) -> np.ndarray:
    """Same as evaluate.one_step_loss but unrounded (rounding to 1e-6 per state adds up to ~1e-5 in L)."""
    if role == "pursuer":
        return V - np.einsum("sab,sa->sb", Q, pi).min(1)
    return np.einsum("sab,sb->sa", Q, pi).max(1) - V


def discounted_loss(game: Game, pi: np.ndarray, role: str, V_br: np.ndarray, loss: np.ndarray) -> np.ndarray:
    """L = (I - gamma P)^-1 l, where P is the no-capture transition matrix of pi vs its best response."""
    S = len(game.states)
    Q_br = game.q_values(V_br)
    rows = np.arange(S)
    if role == "pursuer":  # evader best-responds: minimize over b
        b = np.einsum("sab,sa->sb", Q_br, pi).argmin(1)
        nxt, w = game.nxt[rows, :, b], pi                    # (S, A_pursuer)
    else:                  # pursuer best-responds: maximize over a
        a = np.einsum("sab,sb->sa", Q_br, pi).argmax(1)
        nxt, w = game.nxt[rows, a, :], pi                    # (S, A_evader)
    P = np.zeros((S, S))
    s_idx, j = np.nonzero(nxt >= 0)
    np.add.at(P, (s_idx, nxt[s_idx, j]), w[s_idx, j])
    return np.linalg.solve(np.eye(S) - game.gamma * P, loss)


def main():
    worst = -np.inf
    for map_name, layout in MAPS.items():
        game = Game(layout, gamma=GAMMA, pursuer_moves=PURSUER_MOVES)
        V, X, Y, _ = shapley(game, tol=1e-11)  # tighter than the study's 1e-7, so numerical error is negligible
        Q = game.q_values(V)
        caches = {n: load_cache(cache_path(HERE / "results", p, map_name))
                  for n, p in (("jev", JevPlayer()), ("llm", LLMPlayer()))}
        print(f"\n== {map_name}   (max over states of exploitability - bound; must be <= 0)")
        for role in ROLES:
            pols = {"minimax": X if role == "pursuer" else Y,
                    **{n: policy_from_cache(game, c, role) for n, c in caches.items()},
                    **{f"{n}-argmax": policy_from_cache(game, c, role, argmax=True) for n, c in caches.items()},
                    "greedy": greedy_policy(game, role), "random": random_policy(game, role)}
            for name, pi in pols.items():
                V_br = best_response(game, pi, "evader" if role == "pursuer" else "pursuer")
                expl = V - V_br if role == "pursuer" else V_br - V
                L = discounted_loss(game, pi, role, V_br, one_step_loss(V, Q, pi, role))
                gap = (expl - L).max()
                worst = max(worst, gap)
                tight = np.median(expl[L > 1e-6] / L[L > 1e-6]) if (L > 1e-6).any() else 1.0
                print(f"  {role:<8} {name:<14} max(expl - bound) = {gap:+.1e}   median expl/bound = {tight:.2f}")
    print(f"\nbound holds everywhere: {worst <= 1e-8} (worst {worst:+.1e})")


if __name__ == "__main__":
    main()
