"""The three maps. Each game starts with the pursuer top-left and the evader bottom-right.

Picked by solving candidates (see NOTES.md): the game gets harder for the pursuer as maps grow
(V* 0.60 -> 0.46 -> 0.31), so capture rate within 30 steps stops being ~100% and carries information.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from game import MAPS as PHASE1_MAPS  # noqa: E402

MAPS = {
    "5x5_pillars": PHASE1_MAPS["5x5_pillars"],
    # scattered walls; the start is not the hardest state for the pursuer
    "6x6_walls": """
        ......
        .##.#.
        ......
        .#.##.
        ......
        ......
    """,
    # outer ring around an inner room with 4 doors and a center pillar
    "7x7_ring": """
        .......
        .##.##.
        .#...#.
        ...#...
        .#...#.
        .##.##.
        .......
    """,
}


def start_cells(game):
    rows, cols = len(game.grid), len(game.grid[0])
    return (0, 0), (rows - 1, cols - 1)
