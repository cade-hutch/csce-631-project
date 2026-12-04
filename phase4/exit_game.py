"""Pursuit with exits (a reach-avoid game): the evader tries to reach an exit, the pursuer guards them.

Same grid, moves and capture rule as game.Game. Exits are 'X' cells in the layout (the pursuer may
stand on them). Each step, after both players move, capture (same cell or swap) is checked first, so
capture beats escape on the same step. Then, if the evader ended on an exit, it escaped.

Two payoffs (V is always the pursuer's value, pursuer maximizes, so best_response, exploitability and
requires_mixing from solver.py work unchanged):

  payoff="escape" (default)      capture 1, escape 0, otherwise (1 - gamma) + gamma * V(next)
      The evader gets gamma**(k-1) for escaping on step k and 0 if it never does; V = 1 - that.
      Catching and holding the evader off forever are equally good for the pursuer.
  payoff="capture-or-escape"     capture 1, escape -1, otherwise gamma * V(next)
      The original game's payoff plus a loss for an escape: never ending is worth 0, so the pursuer
      has to trade off chasing against guarding.

States are (pursuer cell, evader cell) with the two different and the evader not on an exit.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from game import ROLES, Game  # noqa: E402

CAUGHT, ESCAPED = -1, -2
PAYOFFS = ("escape", "capture-or-escape")


class ExitGame(Game):
    def __init__(self, layout: str, gamma: float = 0.95, pursuer_moves: str = "8", evader_moves: str = "4",
                 payoff: str = "escape"):
        if payoff not in PAYOFFS:
            raise ValueError(f"payoff must be one of {PAYOFFS}")
        super().__init__(layout, gamma, pursuer_moves, evader_moves)
        self.payoff = payoff
        self.v_min = 0.0 if payoff == "escape" else -1.0  # pursuer's worst value (immediate escape)
        self.v0 = 1.0 if payoff == "escape" else 0.0      # Shapley start: the value of never ending
        self.exits = frozenset(i for i, (r, c) in enumerate(self.cells) if self.grid[r][c] == "X")
        if not self.exits:
            raise ValueError("no exits ('X') in the layout")
        n = len(self.cells)
        self.states = [(p, e) for p in range(n) for e in range(n) if p != e and e not in self.exits]
        self.index = {s: k for k, s in enumerate(self.states)}

        # nxt[s, a, b] = next state, CAUGHT or ESCAPED
        mp, me = self.move["pursuer"], self.move["evader"]
        self.nxt = np.empty((len(self.states), mp.shape[1], me.shape[1]), dtype=int)
        for k, (p, e) in enumerate(self.states):
            for a, p2 in enumerate(mp[p].tolist()):
                for b, e2 in enumerate(me[e].tolist()):
                    if p2 == e2 or (p2 == e and e2 == p):
                        self.nxt[k, a, b] = CAUGHT
                    elif e2 in self.exits:
                        self.nxt[k, a, b] = ESCAPED
                    else:
                        self.nxt[k, a, b] = self.index[(p2, e2)]
        self.captured = self.nxt == CAUGHT
        self.escaped = self.nxt == ESCAPED

    def q_values(self, V: np.ndarray, s=slice(None)) -> np.ndarray:
        """Q[s, a, b] (or Q[a, b] for one state s): pursuer payoff of joint action (a, b), given V."""
        nxt = self.nxt[s]
        later = self.gamma * V[np.maximum(nxt, 0)]
        if self.payoff == "escape":
            return np.where(nxt == CAUGHT, 1.0, np.where(nxt == ESCAPED, 0.0, (1 - self.gamma) + later))
        return np.where(nxt == CAUGHT, 1.0, np.where(nxt == ESCAPED, -1.0, later))


def guard_post(game: ExitGame) -> int:
    """The cell whose farthest exit is nearest for the pursuer (the best single place to guard from);
    ties go to the cell nearest the exits overall, then the most central one."""
    d, exits = game.dist["pursuer"], sorted(game.exits)
    return min(range(len(game.cells)), key=lambda i: (d[i, exits].max(), d[i, exits].sum(), d[i].sum(), i))


def start_state(game: ExitGame, start: tuple | None = None, min_gap: int = 4) -> int:
    """`start` = (pursuer (r, c), evader (r, c)) if given (the maps' fixed starts are in exit_maps.STARTS).
    Otherwise the pursuer starts on the guard post and the evader on the cell farthest from every exit,
    among cells at least `min_gap` pursuer moves away."""
    if start is not None:
        return game.state_of(*start)
    p = guard_post(game)
    d_p, d_e, exits = game.dist["pursuer"], game.dist["evader"], sorted(game.exits)
    cand = [k for k, (pp, e) in enumerate(game.states) if pp == p and d_p[p, e] >= min_gap]
    if not cand:
        raise ValueError(f"no evader cell {min_gap}+ moves from the guard post")
    return max(cand, key=lambda k: (d_e[game.states[k][1], exits].min(), -k))


def random_start(game: ExitGame, rng, min_gap: int = 4) -> int:
    """A uniformly random state with the players at least `min_gap` pursuer moves apart."""
    d_p = game.dist["pursuer"]
    while True:
        k = int(rng.integers(len(game.states)))
        p, e = game.states[k]
        if d_p[p, e] >= min_gap:
            return k


# ----------------------------------------------------------------------------- baselines


def greedy_policy(game: ExitGame, role: str) -> np.ndarray:
    """One-step heuristics, with ties split evenly.
    Evader: maximize its best lead over the pursuer to any exit, max_x d_P(p, x) - d_E(e', x); then stay
    far from the pursuer.  Pursuer: minimize the evader's best lead, max_x d_P(p', x) - d_E(e, x) (guard the
    most threatened exit); then get close to the evader."""
    d_p, d_e = game.dist["pursuer"], game.dist["evader"]
    exits = sorted(game.exits)
    pi = np.zeros((len(game.states), len(game.actions[role])))
    for k, (p, e) in enumerate(game.states):
        if role == "evader":
            dests = game.move["evader"][e]
            lead = (d_p[p, exits][None, :] - d_e[dests][:, exits]).max(1)
            score = lead * 1000 + d_p[p, dests]
            score = np.where(game.legal["evader"][e], score, -np.inf)
            best = score == score.max()
        else:
            dests = game.move["pursuer"][p]
            lead = (d_p[dests][:, exits] - d_e[e, exits][None, :]).max(1)
            score = lead * 1000 + d_p[dests, e]
            score = np.where(game.legal["pursuer"][p], score, np.inf)
            best = score == score.min()
        pi[k] = best / best.sum()
    return pi


def random_policy(game: ExitGame, role: str) -> np.ndarray:
    me = ROLES.index(role)
    pi = np.array([game.legal[role][s[me]] for s in game.states], dtype=float)
    return pi / pi.sum(1, keepdims=True)


# ----------------------------------------------------------------------------- outcomes


def _chain(game: ExitGame, X: np.ndarray, Y: np.ndarray):
    """P(caught this step | s), P(escape this step | s), and the sparse transition matrix among live states."""
    from scipy.sparse import csr_matrix

    S = len(game.states)
    joint = X[:, :, None] * Y[:, None, :]
    p_caught = (joint * game.captured).sum((1, 2))
    p_escape = (joint * game.escaped).sum((1, 2))
    s, a, b = np.nonzero(game.nxt >= 0)
    T = csr_matrix((joint[s, a, b], (s, game.nxt[s, a, b])), shape=(S, S))  # duplicates are summed
    return p_caught, p_escape, T


def escape_stats(game: ExitGame, X: np.ndarray, Y: np.ndarray, start: int, horizon: int = 30):
    """Exact (no sampling): P(escape within `horizon` steps), P(caught within it), expected steps played
    (counted as `horizon` if the game is still going). The rest of the probability is 'held'."""
    p_caught, p_escape, T = _chain(game, X, Y)
    d = np.zeros(len(game.states))
    d[start] = 1.0
    escaped = caught = length = 0.0
    for _ in range(horizon):
        length += d.sum()
        escaped += d @ p_escape
        caught += d @ p_caught
        d = T.T @ d
    return escaped, caught, length


def outcome_probs(game: ExitGame, X: np.ndarray, Y: np.ndarray, horizon: int = 30):
    """Per state: P(escape within `horizon` steps), P(caught within it), when the game starts there."""
    p_caught, p_escape, T = _chain(game, X, Y)
    esc, cau = np.zeros(len(game.states)), np.zeros(len(game.states))
    for _ in range(horizon):
        esc, cau = p_escape + T @ esc, p_caught + T @ cau
    return esc, cau
