"""Simultaneous-move pursuit-evasion on a small gridworld, plus the two baseline policies.

State = (pursuer cell, evader cell). Each step both players move at the same time; moving into
a wall or off the grid leaves you where you are. The pursuer captures the evader if they end on
the same cell or swap cells, and capture ends the game.

The evader has 5 actions (stay + 4 directions). By default the pursuer also gets the 4 diagonals
(9 actions). With equal 4-direction moves the game is degenerate: on any map with a loop the
evader always has a move the pursuer can't reach, so V* = 0 everywhere and nobody ever needs to
randomize (see README).

Zero-sum payoff to the pursuer: gamma**(k-1) if capture happens on step k, and 0 if it never
does. V = 1 means "capture next step for sure"; V near 0 means the evader gets away.

A policy for a player is an array of shape (num_states, num_actions): a probability for each
action in each state. Minimax, greedy, random (and later Jev / the LLM) all use this format.
"""

from collections import deque

import numpy as np

MOVES = {
    "4": [("stay", (0, 0)), ("up", (-1, 0)), ("down", (1, 0)), ("left", (0, -1)), ("right", (0, 1))],
}
MOVES["8"] = MOVES["4"] + [("up-left", (-1, -1)), ("up-right", (-1, 1)),
                           ("down-left", (1, -1)), ("down-right", (1, 1))]

MAPS = {
    # '#' = wall. The pillars give the evader loops to run around.
    "5x5_pillars": """
        .....
        .#.#.
        .....
        .#.#.
        .....
    """,
}

ROLES = ("pursuer", "evader")


class Game:
    def __init__(self, layout: str, gamma: float = 0.95, pursuer_moves: str = "8", evader_moves: str = "4"):
        self.grid = [line.strip() for line in layout.strip().splitlines()]
        self.gamma = gamma
        self.cells = [(r, c) for r, row in enumerate(self.grid) for c, ch in enumerate(row) if ch != "#"]
        cell_index = {cell: i for i, cell in enumerate(self.cells)}
        n = len(self.cells)

        self.actions, self.move, self.legal, self.dist = {}, {}, {}, {}
        for role, kind in zip(ROLES, (pursuer_moves, evader_moves)):
            self.actions[role] = [name for name, _ in MOVES[kind]]
            # move[role][i, a] = cell you end up in after action a from cell i (blocked = stay)
            move = np.array([[cell_index.get((r + dr, c + dc), i) for _, (dr, dc) in MOVES[kind]]
                             for i, (r, c) in enumerate(self.cells)])
            legal = move != np.arange(n)[:, None]  # action is "stay" or actually changes cell
            legal[:, 0] = True
            self.move[role], self.legal[role] = move, legal
            self.dist[role] = self._shortest_paths(move)  # moves this role needs between two cells

        # states are (pursuer cell, evader cell) with the two different
        self.states = [(p, e) for p in range(n) for e in range(n) if p != e]
        self.index = {s: k for k, s in enumerate(self.states)}

        # nxt[s, a, b] = next state after pursuer action a, evader action b; -1 means captured
        mp, me = self.move["pursuer"], self.move["evader"]
        self.nxt = np.empty((len(self.states), mp.shape[1], me.shape[1]), dtype=int)
        for k, (p, e) in enumerate(self.states):
            for a, p2 in enumerate(mp[p].tolist()):
                for b, e2 in enumerate(me[e].tolist()):
                    caught = p2 == e2 or (p2 == e and e2 == p)
                    self.nxt[k, a, b] = -1 if caught else self.index[(p2, e2)]
        self.captured = self.nxt < 0

    def state_of(self, pursuer_rc, evader_rc) -> int:
        return self.index[(self.cells.index(pursuer_rc), self.cells.index(evader_rc))]

    def q_values(self, V: np.ndarray) -> np.ndarray:
        """Q[s, a, b]: pursuer payoff of joint action (a, b) in state s, given next-state values V."""
        return np.where(self.captured, 1.0, self.gamma * V[np.maximum(self.nxt, 0)])

    @staticmethod
    def _shortest_paths(move: np.ndarray) -> np.ndarray:
        """dist[i, j] = fewest moves from cell i to cell j (BFS)."""
        n = len(move)
        dist = np.full((n, n), np.inf)
        for src in range(n):
            dist[src, src] = 0
            queue = deque([src])
            while queue:
                u = queue.popleft()
                for v in set(move[u].tolist()):
                    if dist[src, v] == np.inf:
                        dist[src, v] = dist[src, u] + 1
                        queue.append(v)
        return dist


# ----------------------------------------------------------------------------- baselines


def random_policy(game: Game, role: str) -> np.ndarray:
    """Uniform over legal actions."""
    me = ROLES.index(role)
    pi = np.array([game.legal[role][s[me]] for s in game.states], dtype=float)
    return pi / pi.sum(1, keepdims=True)


def greedy_policy(game: Game, role: str) -> np.ndarray:
    """Pursuer: step to minimize its distance to the evader's *current* cell.
    Evader: step to maximize the pursuer's distance to it. Ties split evenly."""
    d_p = game.dist["pursuer"]
    pi = np.zeros((len(game.states), len(game.actions[role])))
    for k, (p, e) in enumerate(game.states):
        if role == "pursuer":
            d = np.where(game.legal[role][p], d_p[game.move[role][p], e], np.inf)
            best = d == d.min()
        else:
            d = np.where(game.legal[role][e], d_p[p, game.move[role][e]], -np.inf)
            best = d == d.max()
        pi[k] = best / best.sum()
    return pi
