"""Exit maps ('X' = exit, '#' = wall), built from the real-time demo's generators so the same
structure scales. MAPS are the ones the viewer plays; SCAN_* is the layout scan in solve_exits.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "real_time_demo"))
from maps_rt import pillar_map, rooms_map  # noqa: E402


def with_exits(layout: str, cells) -> str:
    grid = [list(row) for row in layout.strip().splitlines()]
    for r, c in cells:
        if grid[r][c] == "#":
            raise ValueError(f"exit {(r, c)} is a wall")
        grid[r][c] = "X"
    return "\n".join("".join(row) for row in grid)


def corners(n):
    return [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)]


def top_corners(n):
    return [(0, 0), (0, n - 1)]


def mid_sides(n):
    return [(n // 2, 0), (n // 2, n - 1)]


MAPS = {
    # open map with pillars, exits in the top-left and top-right corners
    "9x9_top": with_exits(pillar_map(9), top_corners(9)),
    # the same, 9 wide and 7 tall (the top 7 rows of 9x9_top's pattern): shorter games for the turns clock
    "9x7_top": with_exits("\n".join(pillar_map(9).splitlines()[:7]), top_corners(9)),
    # 9 rooms (3x3 each) joined by doors, exits in the top-left and top-right corners
    "11x11_top": with_exits(rooms_map(11), top_corners(11)),
}

# Fixed starts, (pursuer, evader): pursuer top-center, evader bottom-center.
STARTS = {
    "9x9_top": ((0, 4), (8, 4)),
    "9x7_top": ((0, 4), (6, 4)),
    "11x11_top": ((0, 5), (10, 5)),
}

RING7 = """
.......
.##.##.
.#...#.
...#...
.#...#.
.##.##.
.......
"""

SCAN_BASES = {
    "7x7_open": "\n".join(["." * 7] * 7),
    "7x7_ring": RING7,
    "9x9_pillars": pillar_map(9),
    "9x9_open": "\n".join(["." * 9] * 9),
}


def scan_exits(n: int) -> dict:
    m = n // 2
    return {"1_top": [(0, m)],
            "2_corners_top": [(0, 0), (0, n - 1)],
            "2_corners_diag": [(0, 0), (n - 1, n - 1)],
            "2_mid_sides": mid_sides(n),
            "4_corners": corners(n),
            "gate2_top": [(0, m - 1), (0, m)],
            "gate3_top": [(0, m - 1), (0, m), (0, m + 1)],
            "edge_top": [(0, c) for c in range(n)]}
