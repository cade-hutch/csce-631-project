"""Shared look for every figure: palette, fonts, axes, and a few drawing helpers.

Colors follow the entity, never the figure: the LLM is always blue, Jev always orange, greedy always aqua,
minimax a dark neutral (the reference), random a light neutral (context). The three hues are slots 1-3 of
the dataviz reference palette; that set passes the colorblind-safety validator for all pairs. Orange and
aqua sit below 3:1 contrast on white, so every figure names its series in a legend or label beside the mark.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

# ---------------------------------------------------------------- palette
INK = "#191919"        # primary text
INK2 = "#666666"       # secondary text: ticks, axis titles, legend
GRID = "#e7e7e7"       # gridlines (hairline)
AXIS = "#c2c2c2"       # baseline / axis
SURFACE = "#ffffff"
WALL = "#5c5c5c"       # walls in map drawings

COLOR = {
    "llm": "#257de0",      # slot 1 blue
    "jev": "#f47230",      # slot 2 orange
    "greedy": "#00b894",   # slot 3 aqua
    "minimax": "#4d4d4d",  # reference: dark neutral
    "random": "#c2c2c2",   # context: light neutral
}
LABEL = {"llm": "LLM", "jev": "Jev", "greedy": "Greedy", "minimax": "Minimax", "random": "Random"}

# prompt v1 -> v2 is drawn hollow -> filled in the model's own color (shape, not a new hue, carries it)

# sequential blue ramp (100 -> 700) for magnitudes such as V*
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

MAP_LABEL = {"5x5_pillars": "5x5 pillars", "6x6_walls": "6x6 walls", "7x7_ring": "7x7 ring"}

FULL_WIDTH = 6.5   # inches: text width of a letter-size page with 1in margins
HALF_WIDTH = 3.2


def setup():
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 8,
        "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlepad": 6,
        "axes.labelsize": 8, "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.fontsize": 7.5, "legend.frameon": False, "legend.labelcolor": INK2,
        "legend.handlelength": 1.2, "legend.handletextpad": 0.5, "legend.columnspacing": 1.4,
        "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "axes.unicode_minus": False,  # plain ASCII hyphen-minus on tick labels, like the report text
    })


def ygrid(ax):
    """Recessive solid hairline gridlines on y only, behind the data."""
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def panel_label(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, fontweight="bold", color=INK)


def rounded_bar(ax, x, height, width, color, bottom=0.0, r_pt=1.6, zorder=3, alpha=1.0):
    """Vertical bar with a rounded data end (top) and a square baseline. Call after the axes
    limits and the figure layout are final, since the radius is converted from points to data units."""
    if height <= 0:
        return
    bbox = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px = ax.figure.dpi / 72
    rx = min(r_pt * px / bbox.width * (x1 - x0), width / 2)
    ry = min(r_pt * px / bbox.height * (y1 - y0), height)
    L, R, B, T = x - width / 2, x + width / 2, bottom, bottom + height
    k = 0.5523  # cubic Bezier approximation of a quarter circle
    verts = [(L, B), (L, T - ry), (L, T - ry + k * ry), (L + rx - k * rx, T), (L + rx, T),
             (R - rx, T), (R - rx + k * rx, T), (R, T - ry + k * ry), (R, T - ry), (R, B), (L, B)]
    C = MPath.CURVE4
    codes = [MPath.MOVETO, MPath.LINETO, C, C, C, MPath.LINETO, C, C, C, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder, alpha=alpha))


def dot(ax, x, y, color, size=5.5, zorder=4, hollow=False, **kw):
    """Marker with a 0.8pt surface-colored ring so it stays legible where it overlaps lines or other dots."""
    ax.plot(x, y, "o", ms=size, mfc=SURFACE if hollow else color, mec=color if hollow else SURFACE,
            mew=1.1 if hollow else 0.8, zorder=zorder, ls="none", **kw)


def save(fig, path_stem: Path):
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(path_stem.with_suffix(f".{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  saved {path_stem.relative_to(path_stem.parent.parent)}.png/.pdf")
