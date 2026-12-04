"""Maps of any size for the real-time demo, without enumerating states.

`LiteGame` has the same rules and the same interface the real-time code uses (grid, cells, actions,
move, legal, states[k], index[(p, e)], state_of), but a state is just k = p * n_cells + e, computed on
demand. A 21x21 map has ~100k states; the study's `Game` would build a transition table for all of
them (and the solver would take hours). Model-vs-model games need neither.
"""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from game import MOVES, ROLES  # noqa: E402


def pillar_map(n: int) -> str:
    """Open map: the 5x5_pillars pattern at any odd size (a wall wherever row and column are both odd)."""
    if n < 3 or n % 2 == 0:
        raise ValueError("pillar maps need an odd size >= 3")
    return "\n".join("".join("#" if r % 2 and c % 2 else "." for c in range(n)) for r in range(n))


def rooms_map(n: int, room: int = 3) -> str:
    """A grid of room x room rooms split by 1-cell walls, with a 1-cell door in the middle of every wall
    between two rooms. The same pattern at every size, just more rooms. Sizes: (room + 1) * R - 1."""
    step = room + 1
    if n < step or (n + 1) % step:
        raise ValueError(f"rooms maps need size = {step} * R - 1, e.g. {', '.join(str(step * r - 1) for r in range(2, 7))}")
    grid = []
    for r in range(n):
        row = ""
        for c in range(n):
            wall_row, wall_col = (r + 1) % step == 0, (c + 1) % step == 0
            door = (wall_row and not wall_col and c % step == room // 2) or \
                   (wall_col and not wall_row and r % step == room // 2)
            row += "#" if (wall_row or wall_col) and not door else "."
        grid.append(row)
    return "\n".join(grid)


def maze_map(n: int, braid: float = 0.25, seed: int | None = None) -> str:
    """A maze (recursive backtracker) with a fraction `braid` of its remaining walls removed to make loops.
    Same rules at every size; the seed defaults to the size, so each size is always the same maze.
    Cells sit at even (row, col); odd sizes only."""
    if n < 3 or n % 2 == 0:
        raise ValueError("maze maps need an odd size >= 3")
    rng = random.Random(n if seed is None else seed)
    k = (n + 1) // 2
    grid = [["#"] * n for _ in range(n)]
    for i in range(k):
        for j in range(k):
            grid[2 * i][2 * j] = "."
    stack, seen = [(0, 0)], {(0, 0)}
    while stack:
        i, j = stack[-1]
        nbrs = [(i + di, j + dj) for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0))
                if 0 <= i + di < k and 0 <= j + dj < k and (i + di, j + dj) not in seen]
        if not nbrs:
            stack.pop()
            continue
        ni, nj = rng.choice(nbrs)
        grid[i + ni][j + nj] = "."  # the wall cell between (2i, 2j) and (2ni, 2nj)
        seen.add((ni, nj))
        stack.append((ni, nj))
    walls = [(r, c) for r in range(n) for c in range(n) if grid[r][c] == "#" and r % 2 != c % 2]
    rng.shuffle(walls)
    for r, c in walls[:round(braid * len(walls))]:
        grid[r][c] = "."
    return "\n".join("".join(row) for row in grid)


LAYOUTS = {
    "pillars": lambda n, variant: pillar_map(n),
    "rooms": lambda n, variant: rooms_map(n),
    "maze": lambda n, variant: maze_map(n),                                # one fixed maze per size
    "mazes": lambda n, variant: maze_map(n, seed=1000 * n + variant),      # a different maze per variant
}
DEFAULT_SIZES = {"pillars": [5, 9, 13, 17, 21], "rooms": [7, 11, 15, 19, 23],
                 "maze": [7, 11, 15, 19, 23], "mazes": [7, 11, 15, 19, 23]}


def make_layout(layout: str, n: int, variant: int = 0) -> str:
    """variant only matters for "mazes": game g of a sweep plays maze variant g, the same for every evader."""
    return LAYOUTS[layout](n, variant)


class _Pairs:
    """states[k] -> (p, e) and index[(p, e)] -> k, for k = p * n + e."""

    def __init__(self, n: int):
        self.n = n

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return key[0] * self.n + key[1]
        return divmod(int(key), self.n)

    def __len__(self):
        return self.n * self.n


class LiteGame:
    def __init__(self, layout: str, pursuer_moves: str = "8", evader_moves: str = "4"):
        self.grid = [line.strip() for line in layout.strip().splitlines()]
        self.cells = [(r, c) for r, row in enumerate(self.grid) for c, ch in enumerate(row) if ch != "#"]
        cell_index = {cell: i for i, cell in enumerate(self.cells)}
        n = len(self.cells)
        self.actions, self.move, self.legal = {}, {}, {}
        for role, kind in zip(ROLES, (pursuer_moves, evader_moves)):
            self.actions[role] = [name for name, _ in MOVES[kind]]
            move = np.array([[cell_index.get((r + dr, c + dc), i) for _, (dr, dc) in MOVES[kind]]
                             for i, (r, c) in enumerate(self.cells)])
            legal = move != np.arange(n)[:, None]
            legal[:, 0] = True
            self.move[role], self.legal[role] = move, legal
        self.states = self.index = _Pairs(n)

    def state_of(self, pursuer_rc, evader_rc) -> int:
        return self.index[(self.cells.index(pursuer_rc), self.cells.index(evader_rc))]

    def random_state(self, rng) -> int:
        p, e = rng.choice(len(self.cells), 2, replace=False)
        return self.index[(int(p), int(e))]
