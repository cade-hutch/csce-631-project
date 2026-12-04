"""Make every figure for the report from the saved results (no API calls).

    python make_figures.py                 # all figures (~30 s; A1 recomputes best responses)
    python make_figures.py --only 3 4 A2   # some of them

Main figures go to main/, appendix figures to appendix/, each as .png (300 dpi) and .pdf.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import style as S  # noqa: E402
from style import AXIS, COLOR, GRID, INK, INK2, LABEL, SURFACE, WALL  # noqa: E402

MAIN, APPX = HERE / "main", HERE / "appendix"
MAPS = D.MAP_NAMES
SHORT = {"5x5_pillars": "5x5", "6x6_walls": "6x6", "7x7_ring": "7x7"}


# ============================================================================ helpers


def draw_map(ax, game, shade=None, vmin=0.0, vmax=1.0, rings=(), window=None):
    """Grid with walls. shade: {(r, c): value} filled from the blue ramp; rings: cells marked with a ring;
    window: (row0, row1, col0, col1), half-open, to show only part of the map."""
    rows, cols = len(game.grid), len(game.grid[0])
    r0, r1, c0, c1 = window or (0, rows, 0, cols)
    for r in range(r0, r1):
        for c in range(c0, c1):
            if game.grid[r][c] == "#":
                fc, ec = WALL, SURFACE
            elif shade is not None and (r, c) in shade:
                fc, ec = S.BLUE_RAMP((shade[(r, c)] - vmin) / (vmax - vmin)), SURFACE
            else:
                fc, ec = SURFACE, GRID
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=fc, edgecolor=ec, lw=0.8))
    for (r, c) in rings:
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.13, facecolor=SURFACE, edgecolor=INK, lw=0.7, zorder=4))
    ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, edgecolor=AXIS, lw=0.8))
    ax.set_xlim(c0 - 0.05, c1 + 0.05)
    ax.set_ylim(r1 + 0.05, r0 - 0.05)
    ax.set_aspect("equal")
    ax.axis("off")


def token(ax, rc, who, radius=0.34, fontsize=6.5):
    """Pursuer: filled dark disc with P. Evader: white disc with a dark ring and E."""
    x, y = rc[1] + 0.5, rc[0] + 0.5
    pursuer = who == "P"
    ax.add_patch(Circle((x, y), radius, facecolor=INK if pursuer else SURFACE, edgecolor=SURFACE if pursuer else INK,
                        lw=0.8 if pursuer else 1.0, zorder=5))
    ax.text(x, y + 0.02, who, color=SURFACE if pursuer else INK, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", zorder=6)


def legend_handles(names, kind="dot"):
    if kind == "dot":
        return [Line2D([], [], marker="o", ls="none", ms=5.5, mfc=COLOR[n], mec=SURFACE, label=LABEL[n]) for n in names]
    return [Rectangle((0, 0), 1, 1, facecolor=COLOR[n], edgecolor="none", label=LABEL[n]) for n in names]


def zero_mark(ax, x, width, label="0"):
    """A visible marker for a bar whose value is exactly zero."""
    ax.plot([x - width / 2, x + width / 2], [0, 0], color=INK2, lw=1.2, solid_capstyle="butt", zorder=4)
    ax.text(x, ax.get_ylim()[1] * 0.02, label, ha="center", va="bottom", fontsize=6.5, color=INK2)


# ============================================================================ main figures


def fig1(compact=False):
    """The game: the three maps, a state whose equilibrium is mixed, and why the pursuer needs diagonals.
    compact=True keeps only the top row (maps and the guessing game), for the report's main text."""
    if compact:
        fig = plt.figure(figsize=(S.FULL_WIDTH, 1.95))
        top = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.95, 1.35], wspace=0.25,
                               left=0.03, right=0.99, top=0.85, bottom=0.12)
    else:
        fig = plt.figure(figsize=(S.FULL_WIDTH, 3.9))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1], hspace=0.42, left=0.03, right=0.99, top=0.92, bottom=0.13)
        top = gs[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 0.95, 1.35], wspace=0.25)
        bot = gs[1].subgridspec(1, 2, wspace=0.3)

    for i, m in enumerate(MAPS):
        ax = fig.add_subplot(top[0, i])
        game, V, *_ = D.solved(m)
        draw_map(ax, game)
        p, e = D.start_cells(game)
        token(ax, p, "P")
        token(ax, e, "E")
        ax.set_title(S.MAP_LABEL[m], fontsize=8, pad=4)
        if i == 0:
            S.panel_label(ax, "a", x=0.0, y=1.06)

    # (b) the mixed-equilibrium state with the highest value on 5x5, zoomed in: a guessing game
    game, V, X, Y, Q, mixed = D.solved("5x5_pillars")
    req = mixed["pursuer"] | mixed["evader"]
    k = int(np.flatnonzero(req)[np.argmax(V[req])])
    p_cell, e_cell = (game.cells[i] for i in game.states[k])
    ax = fig.add_subplot(top[0, 3])
    window = (2, 5, 2, 5)
    draw_map(ax, game, window=window)
    token(ax, p_cell, "P", radius=0.2, fontsize=6.5)
    token(ax, e_cell, "E", radius=0.2, fontsize=6.5)
    S.panel_label(ax, "b", x=0.0, y=1.06)
    ax.text(0.03, 1.06, "A state that needs mixing", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, fontweight="bold", color=INK)
    ax.text(0.5, -0.04, "5x5, bottom-right corner\narrows: pursuer black, evader gray", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.3, color=INK2, linespacing=1.3)
    support = {}
    for role, pi, here, off in (("pursuer", X[k], p_cell, -0.12), ("evader", Y[k], e_cell, 0.12)):
        here_i = game.cells.index(here)
        support[role] = []
        for a, prob in enumerate(pi):
            if prob < 0.01:
                continue
            dest = game.cells[game.move[role][here_i, a]]
            support[role].append((game.actions[role][a], prob, a))
            (r0, c0), (r1, c1) = here, dest
            d = np.array([c1 - c0, r1 - r0], float)
            u = d / np.linalg.norm(d)
            n = np.array([-u[1], u[0]]) * off  # sideways offset so the two opposite arrows don't overlap
            start = np.array([c0 + 0.5, r0 + 0.5]) + n + u * 0.2
            end = np.array([c1 + 0.5, r1 + 0.5]) + n - u * 0.12
            ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, lw=1.2,
                                         color=INK if role == "pursuer" else INK2, zorder=7))

    # outcome table: which joint moves end in a capture
    tx = fig.add_subplot(top[0, 4])
    tx.axis("off")
    tx.set_xlim(0, 1)
    tx.set_ylim(0, 1)
    rows_, cols_ = support["pursuer"], support["evader"]
    cw, ch, x0, y0 = 0.28, 0.17, 0.43, 0.68
    tx.text(x0 - 0.03, y0 + 0.02, "columns: evader\nrows: pursuer", ha="right", va="bottom", fontsize=6.3,
            color=INK2, linespacing=1.25)
    for j, (name, prob, b) in enumerate(cols_):
        tx.text(x0 + cw * (j + 0.5), y0 + 0.02, f"{name}\n{prob:.0%}", ha="center", va="bottom", fontsize=6.5,
                color=INK, linespacing=1.25)
    for i, (name, prob, a) in enumerate(rows_):
        tx.text(x0 - 0.03, y0 - ch * (i + 0.5), f"{name} {prob:.0%}", ha="right", va="center", fontsize=6.2, color=INK)
        for j, (_, _, b) in enumerate(cols_):
            caught = bool(game.captured[k, a, b])
            tx.add_patch(Rectangle((x0 + cw * j, y0 - ch * (i + 1)), cw, ch, facecolor=GRID if caught else SURFACE,
                                   edgecolor=AXIS, lw=0.6))
            tx.text(x0 + cw * (j + 0.5), y0 - ch * (i + 0.5), "caught" if caught else "escapes", ha="center",
                    va="center", fontsize=6.2, color=INK if caught else INK2)
    tx.text(0.5, y0 - 2 * ch - 0.07, f"V* = {V[k]:.2f}. Each side plays 50/50:\nany predictable choice is exploited.",
            ha="center", va="top", fontsize=6.5, color=INK2, linespacing=1.3)

    if compact:
        S.save(fig, MAIN / "fig1_game_compact")
        return

    # (c, d) equal moves vs diagonal pursuer
    vals = {}
    for moves in ("4", "8"):
        for m in MAPS:
            game, V, X, Y, Q, mixed = D.solved(m, moves)
            s0 = game.state_of(*D.start_cells(game))
            vals[(moves, m)] = (V[s0], float((mixed["pursuer"] | mixed["evader"]).mean()))
    cond = [("4", COLOR["random"], "Pursuer moves like the evader (4 directions)"),
            ("8", COLOR["minimax"], "Pursuer also moves diagonally (this study)")]
    for idx, (letter, title, ylim, fmt) in enumerate((("c", "Game value from the start, V*", 0.75, "{:.2f}"),
                                                       ("d", "States that require mixing", 0.20, "{:.0%}"))):
        ax = fig.add_subplot(bot[0, idx])
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, ylim)
        S.ygrid(ax)
        w = 0.24
        for i, m in enumerate(MAPS):
            for j, (moves, color, _) in enumerate(cond):
                x = i + (j - 0.5) * (w + 0.05)
                v = vals[(moves, m)][idx]
                if v <= 1e-9:
                    zero_mark(ax, x, w)
                else:
                    S.rounded_bar(ax, x, v, w, color)
                    ax.text(x, v + ylim * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(range(3), [S.MAP_LABEL[m] for m in MAPS])
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if idx == 1:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(title, loc="left", fontsize=8)
        S.panel_label(ax, letter, x=-0.09, y=1.03)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, facecolor=c, label=lab) for _, c, lab in cond],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    S.save(fig, MAIN / "fig1_game")


def fig2():
    """Where the equilibrium mixes: value maps with the evader at its start cell, and mixing by distance."""
    fig = plt.figure(figsize=(S.FULL_WIDTH, 4.1))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06], height_ratios=[1.1, 1], hspace=0.45, wspace=0.3,
                          left=0.06, right=0.95, top=0.93, bottom=0.1)
    bottom_axes = []
    for i, m in enumerate(MAPS):
        game, V, X, Y, Q, mixed = D.solved(m)
        req = mixed["pursuer"] | mixed["evader"]
        e_cell = D.start_cells(game)[1]
        e = game.cells.index(e_cell)
        shade, rings = {}, []
        for k, (p, ee) in enumerate(game.states):
            if ee == e:
                shade[game.cells[p]] = V[k]
                if req[k]:
                    rings.append(game.cells[p])
        ax = fig.add_subplot(gs[0, i])
        draw_map(ax, game, shade=shade, rings=rings)
        token(ax, e_cell, "E")
        ax.set_title(S.MAP_LABEL[m], fontsize=8, pad=4)
        if i == 0:
            S.panel_label(ax, "a", x=0.0, y=1.06)

        # (b) share of states that require mixing, by how many pursuer moves separate the players
        ax = fig.add_subplot(gs[1, i], sharey=bottom_axes[0] if bottom_axes else None)
        bottom_axes.append(ax)
        dist = np.array([game.dist["pursuer"][p, ee] for p, ee in game.states]).astype(int)
        ks = sorted(set(dist))
        share = [req[dist == d].mean() for d in ks]
        ns = [(dist == d).sum() for d in ks]
        ax.set_xlim(min(ks) - 0.6, max(ks) + 0.6)
        ax.set_ylim(0, 1.05)
        S.ygrid(ax)
        for d, s, n in zip(ks, share, ns):
            if s <= 0:
                zero_mark(ax, d, 0.55)
            else:
                S.rounded_bar(ax, d, s, 0.55, COLOR["minimax"], alpha=1.0 if n >= 20 else 0.35)
        ax.set_xticks(ks, [f"{d}\n{n}" for d, n in zip(ks, ns)], fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        if i == 0:
            ax.set_ylabel("States that require mixing")
            ax.text(-0.02, -0.06, "moves apart\nstates", transform=ax.transAxes, ha="right", va="top",
                    fontsize=6.5, color=INK2)
            S.panel_label(ax, "b", x=-0.2, y=1.06)
            ax.set_title("Share of states that require mixing, by how many pursuer moves separate the players",
                         loc="left", fontsize=8, pad=8)
        else:
            ax.tick_params(axis="y", labelleft=False)
    cax = fig.add_subplot(gs[0, 3])
    sm = plt.cm.ScalarMappable(cmap=S.BLUE_RAMP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=2, color=AXIS)
    cb.set_label("V* (1 = caught next step)", fontsize=7, color=INK2)
    fig.text(0.5, 0.505, "Ring: the equilibrium mixes in that state (pursuer on that cell, evader at E). "
             "Faded bars: fewer than 20 states.", ha="center", fontsize=6.5, color=INK2)
    S.save(fig, MAIN / "fig2_where_mixing")


def fig3():
    """Head-to-head and exploitability, every player, every map. Bars: mean over runs; dots: each run."""
    names = ["minimax", "greedy", "llm", "jev", "random"]
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.6), gridspec_kw=dict(wspace=0.25))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.8, bottom=0.12)
    panels = (("pursuer", "capture_vs_minimax", "Pursuer: catches the minimax evader", "a", 1.1),
              ("evader", "expl_share", "Evader: exploitability (share of worst case)", "b", 0.7))
    w = 0.15
    for ax, (role, key, title, letter, ymax) in zip(axes, panels):
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(0, ymax)
        S.ygrid(ax)
        for i, m in enumerate(MAPS):
            for j, n in enumerate(names):
                x = i + (j - 2) * (w + 0.025)
                vals = D.runs(m, n, role, key) if n in ("llm", "jev") else [D.phase3()[m]["policies"][n][role][key]]
                v = float(np.mean(vals))
                if v <= 1e-9:
                    zero_mark(ax, x, w)
                    continue
                S.rounded_bar(ax, x, v, w, COLOR[n])
                if len(vals) > 1:
                    S.dot(ax, [x] * len(vals), vals, INK, size=3.2, zorder=5)
                if n == "llm":
                    ax.text(x, max(vals) + ymax * 0.035, f"{v:.0%}", ha="center", va="bottom", fontsize=6.3, color=INK)
        ax.set_xticks(range(3), [S.MAP_LABEL[m] for m in MAPS])
        ax.tick_params(axis="x", length=0)
        ax.set_yticks(np.arange(0, round(ymax, 1) + 1e-9, 0.2 if ymax >= 1 else 0.1))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(title, loc="left", fontsize=8)
        S.panel_label(ax, letter, x=-0.07, y=1.03)
    axes[1].text(1.0, 0.98, "lower is better", transform=axes[1].transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
    axes[0].text(1.0, 0.98, "higher is better", transform=axes[0].transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
    handles = legend_handles(names, "bar") + [
        Line2D([], [], marker="o", ls="none", ms=3.2, mfc=INK, mec=SURFACE, label="Each run (mean = bar)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.53, 1.0))
    S.save(fig, MAIN / "fig3_headtohead_exploitability")


def fig4():
    """Main result: top-move probability in pure-equilibrium vs mixing-required states."""
    names = ["minimax", "llm", "jev"]
    fig, axes = plt.subplots(2, 3, figsize=(S.FULL_WIDTH, 3.35), sharey=True, gridspec_kw=dict(hspace=0.5, wspace=0.12))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.1)
    p3 = D.phase3()
    for r, role in enumerate(D.ROLES):
        for c, m in enumerate(MAPS):
            ax = axes[r, c]
            ax.set_xlim(-0.25, 1.25)
            ax.set_ylim(0.38, 1.04)
            S.ygrid(ax)
            for n in names:
                pol = p3[m]["policies"][n][role]
                y = [pol["top_prob_pure"], pol["top_prob_mixed"]]
                ax.plot([0, 1], y, color=COLOR[n], lw=1.6, zorder=3)
                S.dot(ax, [0, 1], y, COLOR[n])
            ax.set_xticks([0, 1], ["Pure\nequilibrium", "Requires\nmixing"] if r == 1 else ["", ""])
            ax.tick_params(axis="x", length=0)
            if r == 0:
                ax.set_title(S.MAP_LABEL[m], fontsize=8)
            if c == 0:
                ax.set_ylabel(f"{role.capitalize()}\nmean top-move probability")
    S.panel_label(axes[0, 0], "a", x=-0.28, y=1.04)
    S.panel_label(axes[1, 0], "b", x=-0.28, y=1.04)
    fig.legend(handles=legend_handles(names), loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0))
    S.save(fig, MAIN / "fig4_randomize_where_needed")


def fig5(compact=False):
    """Prompt ablation for the LLM: v1 (neutral) vs v2 (told its probabilities are a mixed strategy).
    compact=True keeps only panels (a, b), the single-move answers, for the report's main text."""
    ab = D.ablation()
    if compact:
        fig = plt.figure(figsize=(S.FULL_WIDTH, 2.35))
        gs = fig.add_gridspec(1, 2, wspace=0.22, left=0.09, right=0.99, top=0.76, bottom=0.17)
    else:
        fig = plt.figure(figsize=(S.FULL_WIDTH, 4.3))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.55, wspace=0.22,
                              left=0.09, right=0.99, top=0.87, bottom=0.07)

    def tags(m, v):
        return sorted(t for t in ab[m]["metrics"] if t == f"llm-{v}" or (t.startswith(f"llm-{v}-r") and "argmax" not in t))

    def pair(ax, x, v1, v2, ref=None):
        if ref is not None:
            ax.plot([x - 0.3, x + 0.3], [ref, ref], color=COLOR["minimax"], lw=1.6, solid_capstyle="butt", zorder=2)
        m1, m2 = np.mean(v1), np.mean(v2)
        ax.add_patch(FancyArrowPatch((x - 0.12, m1), (x + 0.12, m2), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                     color=AXIS, zorder=3, shrinkA=4, shrinkB=4))
        S.dot(ax, [x - 0.12] * len(v1), v1, COLOR["llm"], hollow=True, size=5)
        S.dot(ax, [x + 0.12] * len(v2), v2, COLOR["llm"], size=5)

    cats = [("pursuer", "pure"), ("pursuer", "mixed"), ("evader", "pure"), ("evader", "mixed")]
    for c, m in enumerate(("5x5_pillars", "7x7_ring")):
        ax = fig.add_subplot(gs[0, c])
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(0, 1.05)
        S.ygrid(ax)
        for i, (role, kind) in enumerate(cats):
            key = f"pure_answers_{kind}"
            v1 = [ab[m]["metrics"][t][role][key] for t in tags(m, "v1")]
            v2 = [ab[m]["metrics"][t][role][key] for t in tags(m, "v2")]
            pair(ax, i, v1, v2, ab[m]["metrics"]["minimax"][role][key])
        ax.set_xticks(range(4), ["Pursuer\npure eq.", "Pursuer\nrequires mixing", "Evader\npure eq.", "Evader\nrequires mixing"],
                      fontsize=6.8)
        ax.tick_params(axis="x", length=0)
        ax.axvline(1.5, color=GRID, lw=0.6, zorder=0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(f"{S.MAP_LABEL[m]}: answers that put at least 99% on one move", loc="left", fontsize=8)
        if c == 0:
            ax.set_ylabel("Share of states")
        S.panel_label(ax, "ab"[c], x=-0.06 if c else -0.13, y=1.03)

    outcomes = (("evader", "expl_share", "Evader exploitability (lower is better)", 0.6, "c"),
                ("pursuer", "capture_vs_minimax", "Pursuer catches the minimax evader", 1.05, "d"))
    for c, (role, key, title, ymax, letter) in enumerate(() if compact else outcomes):
        ax = fig.add_subplot(gs[1, c])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, ymax)
        S.ygrid(ax)
        for i, m in enumerate(("5x5_pillars", "7x7_ring")):
            v1 = [ab[m]["metrics"][t][role][key] for t in tags(m, "v1")]
            v2 = [ab[m]["metrics"][t][role][key] for t in tags(m, "v2")]
            pair(ax, i, v1, v2, ab[m]["metrics"]["minimax"][role][key])
        ax.set_xticks([0, 1], [S.MAP_LABEL["5x5_pillars"], S.MAP_LABEL["7x7_ring"]])
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title(title, loc="left", fontsize=8)
        S.panel_label(ax, letter, x=-0.06 if c else -0.13, y=1.03)
    handles = [Line2D([], [], marker="o", ls="none", ms=5, mfc=SURFACE, mec=COLOR["llm"], mew=1.1,
                      label="LLM, v1: neutral prompt (each run)"),
               Line2D([], [], marker="o", ls="none", ms=5, mfc=COLOR["llm"], mec=SURFACE,
                      label="LLM, v2: told it's a mixed strategy (each run)"),
               Line2D([], [], color=COLOR["minimax"], lw=1.6, solid_capstyle="butt", label="Minimax")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0))
    S.save(fig, MAIN / ("fig5_prompt_ablation_compact" if compact else "fig5_prompt_ablation"))


def fig6():
    """Run-to-run randomness: how often the LLM's top move is the same in every run of the same prompt."""
    groups = [(m, role) for m in ("5x5_pillars", "7x7_ring") for role in D.ROLES]
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    fig.subplots_adjust(left=0.14, right=0.99, top=0.8, bottom=0.17)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 1.12)
    S.ygrid(ax)
    w = 0.3
    kinds = (("pure", COLOR["random"], "Pure-equilibrium states"),
             ("mixed", COLOR["llm"], "States that require mixing"))
    for i, (m, role) in enumerate(groups):
        counts = D.agreement_counts(m)
        for j, (kind, color, _) in enumerate(kinds):
            same, n = counts[(role, kind)]
            x = i + (j - 0.5) * (w + 0.03)
            S.rounded_bar(ax, x, same / n, w, color)
            ax.text(x, same / n + 0.015, f"{same / n:.0%}", ha="center", va="bottom", fontsize=6.3, color=INK)
        (sp, npure), (sm, nmix) = counts[(role, "pure")], counts[(role, "mixed")]
        p = fisher_exact([[sp, npure - sp], [sm, nmix - sm]])[1]
        lab = f"p = {p:.0e}".replace("e-0", "e-") if p < 0.001 else f"p = {p:.2f}"
        ax.text(i, 1.03, lab, ha="center", va="bottom", fontsize=6.5, color=INK2)
    nruns = {m: len([r for r in D.replicates(m, "llm")["metrics"] if r.startswith("llm-r") and "argmax" not in r])
             for m, _ in groups}
    ax.set_xticks(range(len(groups)), [f"{SHORT[m]} {role}\n({nruns[m]} runs)" for m, role in groups])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}" if v <= 1 else ""))
    ax.set_ylabel("Same top move in every run")
    fig.legend(handles=[Rectangle((0, 0), 1, 1, facecolor=c, label=lab) for _, c, lab in kinds],
               loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0))
    S.save(fig, MAIN / "fig6_run_to_run")


# ============================================================================ appendix


def figA1():
    """One-step loss bounds exploitability: every state, every map; one panel per player and role."""
    from check_bound import discounted_loss
    from check_bound import one_step_loss as loss_unrounded
    from solver import best_response

    names = ["llm", "jev", "greedy", "random"]
    fig, axes = plt.subplots(2, 4, figsize=(S.FULL_WIDTH, 3.6), gridspec_kw=dict(wspace=0.18, hspace=0.42))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.12)
    for r, role in enumerate(D.ROLES):
        pts = {}
        for n in names:
            xs, ys = [], []
            for m in MAPS:
                game, V, X, Y, Q, mixed = D.solved(m)
                pi = D.policies(m, role)[n]
                V_br = best_response(game, pi, "evader" if role == "pursuer" else "pursuer")
                xs.append(discounted_loss(game, pi, role, V_br, loss_unrounded(V, Q, pi, role)))
                ys.append(V - V_br if role == "pursuer" else V_br - V)
            pts[n] = np.concatenate(xs), np.concatenate(ys)
        lim = 1.04 * max(max(x.max(), y.max()) for x, y in pts.values())
        for c, n in enumerate(names):
            ax = axes[r, c]
            xs, ys = pts[n]
            ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, zorder=2)
            ax.plot(xs, ys, "o", ms=2.0, mfc=COLOR[n], mec="none", alpha=0.45, zorder=3)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_aspect("equal")
            S.ygrid(ax)
            ax.set_title(f"{LABEL[n]} {role}", loc="left", fontsize=7.5)
            if c:
                ax.tick_params(axis="y", labelleft=False)
            ax.tick_params(labelsize=6.5)
        axes[r, 0].set_ylabel("Exploitability\nfrom that state", fontsize=7)
        axes[r, 0].text(lim * 0.52, lim * 0.56, "= bound", ha="center", va="bottom", fontsize=6, color=INK2,
                        rotation=45, rotation_mode="anchor", transform_rotates_text=True)
    fig.text(0.545, 0.02, "Bound: discounted sum of one-step losses along the path of play against the best response",
             ha="center", fontsize=7, color=INK2)
    S.panel_label(axes[0, 0], "a", x=-0.32, y=1.05)
    S.panel_label(axes[1, 0], "b", x=-0.32, y=1.05)
    S.save(fig, APPX / "figA1_bound")


def figA2():
    """Mean one-step loss per player with a 95% bootstrap CI over states."""
    names = ["greedy", "llm", "jev", "random"]
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.8, bottom=0.12)
    for ax, role in zip(axes, D.ROLES):
        ax.set_xlim(-0.5, 2.5)
        S.ygrid(ax)
        for i, m in enumerate(MAPS):
            for j, n in enumerate(names):
                x = i + (j - 1.5) * 0.17
                mean, lo, hi = D.bootstrap_mean_ci(D.losses(m, role, n))
                ax.plot([x, x], [lo, hi], color=COLOR[n], lw=1.4, zorder=3)
                S.dot(ax, [x], [mean], COLOR[n], size=4.5)
        ax.set_xticks(range(3), [S.MAP_LABEL[m] for m in MAPS])
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"{role.capitalize()}", loc="left", fontsize=8)
    axes[0].set_ylabel("Mean one-step loss (0 = equilibrium)")
    axes[0].set_ylim(0, None)
    S.panel_label(axes[0], "a", x=-0.12)
    S.panel_label(axes[1], "b", x=-0.03)
    fig.legend(handles=legend_handles(names), loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0))
    S.save(fig, APPX / "figA2_one_step_loss")


def figA3():
    """Gap in top-move probability (pure minus mixing-required states), with CI, and each LLM run."""
    names = ["minimax", "llm", "jev"]
    bs = D.state_bootstrap()
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.8, bottom=0.12)
    for ax, role in zip(axes, D.ROLES):
        ax.set_xlim(-0.5, 2.5)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        S.ygrid(ax)
        for i, m in enumerate(MAPS):
            for j, n in enumerate(names):
                x = i + (j - 1) * 0.22
                g = bs[m]["gap"][f"{role}/{n}"]
                ax.plot([x, x], g["ci"], color=COLOR[n], lw=1.4, zorder=3)
                S.dot(ax, [x], [g["gap"]], COLOR[n], size=4.8)
                if n == "llm":
                    rep = D.replicates(m, "llm")
                    if rep:
                        others = [r for r in sorted(rep["metrics"]) if r.startswith("llm-r") and "argmax" not in r][1:]
                        ys = [rep["metrics"][r][role]["top_prob_pure"] - rep["metrics"][r][role]["top_prob_mixed"]
                              for r in others]
                        S.dot(ax, [x + 0.08] * len(ys), ys, COLOR["llm"], hollow=True, size=3.6)
        ax.set_xticks(range(3), [S.MAP_LABEL[m] for m in MAPS])
        ax.tick_params(axis="x", length=0)
        ax.set_title(role.capitalize(), loc="left", fontsize=8)
    axes[0].set_ylabel("Top-move probability:\npure minus requires-mixing states")
    S.panel_label(axes[0], "a", x=-0.14)
    S.panel_label(axes[1], "b", x=-0.03)
    handles = legend_handles(names) + [
        Line2D([], [], marker="o", ls="none", ms=3.6, mfc=SURFACE, mec=COLOR["llm"], mew=1.1, label="LLM, other runs"),
        Line2D([], [], color=INK2, lw=1.4, label="95% CI over states")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.0))
    S.save(fig, APPX / "figA3_gap_ci")


def figA4():
    """Cost per decision: latency (5x5, standard tier) and output tokens, v1 vs v2."""
    ab = D.ablation()
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_WIDTH, 2.5), gridspec_kw=dict(wspace=0.3))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.8, bottom=0.12)

    def runs_of(m, player, v):
        cs = ab[m]["calls"]
        return [cs[t] for t in sorted(cs) if t == f"{player}-{v}" or t.startswith(f"{player}-{v}-r")]

    cols = [("jev", "v1"), ("jev", "v2"), ("llm", "v1"), ("llm", "v2")]
    xt = ["Jev\nv1", "Jev\nv2", "LLM\nv1", "LLM\nv2"]
    ax = axes[0]
    for i, (p, v) in enumerate(cols):
        ys = [c["median_latency_s"] for c in runs_of("5x5_pillars", p, v)]
        S.dot(ax, [i] * len(ys), ys, COLOR[p], hollow=v == "v1", size=5)
        ax.text(i + 0.14, np.mean(ys), f"{np.mean(ys):.2f} s", va="center", fontsize=6.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 20)
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_xlim(-0.5, 3.8)
    ax.set_xticks(range(4), xt)
    ax.set_title("Median latency per decision, 5x5", loc="left", fontsize=8)
    ax.set_ylabel("Seconds (log scale)")
    ax = axes[1]
    group = {}
    for k, m in enumerate(("5x5_pillars", "7x7_ring")):
        for i, (p, v) in enumerate(cols):
            ys = [c["total_output_tokens"] / c["n"] for c in runs_of(m, p, v)]
            x = i + (k - 0.5) * 0.3
            S.dot(ax, [x] * len(ys), ys, COLOR[p], hollow=v == "v1", size=5)
            group.setdefault(i, []).extend(ys)
    ax.set_yscale("log")
    ax.set_ylim(20, 3000)
    ax.set_yticks([30, 100, 300, 1000], ["30", "100", "300", "1,000"])
    for i, ys in group.items():
        lo, hi = min(ys), max(ys)
        ax.text(i, hi * 1.25, f"{lo:,.0f}-{hi:,.0f}" if round(lo) != round(hi) else f"{lo:,.0f}",
                ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(range(4), xt)
    ax.set_title("Output tokens per decision (left dot 5x5, right dot 7x7)", loc="left", fontsize=8)
    ax.set_ylabel("Tokens (log scale)")
    for a in axes:
        a.tick_params(axis="x", length=0)
        a.yaxis.grid(True, which="major", color=GRID, lw=0.6)
        a.yaxis.set_minor_formatter(plt.NullFormatter())
        a.set_axisbelow(True)
    S.panel_label(axes[0], "a", x=-0.12)
    S.panel_label(axes[1], "b", x=-0.12)
    handles = [Line2D([], [], marker="o", ls="none", ms=5, mfc=SURFACE, mec=INK2, mew=1.1, label="v1: neutral prompt"),
               Line2D([], [], marker="o", ls="none", ms=5, mfc=INK2, mec=SURFACE, label="v2: mixed-strategy framing")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0))
    S.save(fig, APPX / "figA4_cost")


def figA5():
    """Prompt ablation for Jev: top-move probability in pure vs mixing-required states, v1 vs v2."""
    ab = D.ablation()
    groups = [(m, role) for m in ("5x5_pillars", "7x7_ring") for role in D.ROLES]
    fig, axes = plt.subplots(1, 4, figsize=(S.FULL_WIDTH, 2.3), sharey=True, gridspec_kw=dict(wspace=0.1))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.78, bottom=0.17)
    for ax, (m, role) in zip(axes, groups):
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(0.4, 0.62)
        S.ygrid(ax)
        for v, hollow in (("v1", True), ("v2", False)):
            pol = ab[m]["metrics"][f"jev-{v}"][role]
            y = [pol["top_prob_pure"], pol["top_prob_mixed"]]
            ax.plot([0, 1], y, color=COLOR["jev"], lw=1.4, zorder=3, alpha=0.6 if hollow else 1.0)
            S.dot(ax, [0, 1], y, COLOR["jev"], hollow=hollow, size=5)
        ax.set_xticks([0, 1], ["Pure\neq.", "Requires\nmixing"])
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"{SHORT[m]} {role}", loc="left", fontsize=8)
    axes[0].set_ylabel("Jev mean top-move\nprobability")
    handles = [Line2D([], [], marker="o", ms=5, mfc=SURFACE, mec=COLOR["jev"], mew=1.1, color=COLOR["jev"], alpha=0.8,
                      label="v1: neutral prompt"),
               Line2D([], [], marker="o", ms=5, mfc=COLOR["jev"], mec=COLOR["jev"], color=COLOR["jev"],
                      label="v2: told it's a mixed strategy")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0))
    S.save(fig, APPX / "figA5_jev_ablation")


def fig7():
    """Section 5 (supplementary experiments). (a) Seconds per decision. (b) A position on the exit map where only one
    pursuer move keeps the hold. (c, d) The exit-game quiz (phase4/quiz.py): share of positions where the move played
    was safe, with 95% Wilson intervals, and a random legal move for reference."""
    import json
    from statistics import median

    sys.path.insert(0, str(HERE.parent / "phase4"))
    import quiz as Q  # noqa: E402  (phase4; no API calls on import)

    s = Q.Solved("9x7_top")
    quiz = json.loads((Q.OUT / "positions.json").read_text())
    answers = {**Q.load_answers(Q.OUT / "answers.jsonl"), **Q.baseline_answers(s, quiz, quiz["seed"])}
    # (a) medians: Jev, nano/none and mini/low from real_time_demo/README.md (15 calls each, one at a time);
    # nano/low from the quiz answers (8 calls at a time)
    nano_low = median(a["latency"] for (c, _, _), a in answers.items() if c == "llm-low")
    speed = [("Jev", "jev", 0.09), ("nano, none", "llm", 0.52), ("nano, low", "llm", nano_low),
             ("mini, low\n(main study)", "llm", 3.38)]
    rows = [("Jev", "jev", "jev"), ("Jev + hints, dist.", "jev", "jev-hd"), ("LLM, none", "llm", "llm-none"),
            ("LLM, low", "llm", "llm-low"), ("LLM, low + hints, dist.", "llm", "llm-low-hd"),
            ("Greedy", "greedy", "greedy")]

    fig = plt.figure(figsize=(S.FULL_WIDTH, 1.95))
    # explicit placement (figure fractions): row labels of (a) and (c) need room that a grid would not leave
    bottom, height = 0.17, 0.66
    ax_a = fig.add_axes([0.105, bottom, 0.15, height])
    ax_b = fig.add_axes([0.295, bottom, 0.225, height])
    ax_c = fig.add_axes([0.7, bottom, 0.115, height])
    ax_d = fig.add_axes([0.872, bottom, 0.115, height], sharey=ax_c)

    # (a) speed: dots on a log axis (no bars: a log axis has no zero to anchor them)
    y = np.arange(len(speed))[::-1]
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.05, 12)
    ax_a.set_ylim(-0.6, len(speed) - 0.4)
    ax_a.xaxis.grid(True, color=GRID, lw=0.6)
    ax_a.set_axisbelow(True)
    for yi, (label, who, sec) in zip(y, speed):
        S.dot(ax_a, sec, yi, COLOR[who])
        ax_a.text(sec * 1.35, yi, f"{sec:.2f} s", va="center", fontsize=6.3, color=INK)
    ax_a.set_yticks(y, [row[0] for row in speed])
    ax_a.set_xticks([0.1, 1, 10], ["0.1 s", "1 s", "10 s"])
    ax_a.xaxis.set_minor_locator(plt.NullLocator())
    ax_a.tick_params(axis="y", length=0)
    ax_a.spines["left"].set_visible(False)
    ax_a.set_title("Time per move", loc="left", fontsize=8)
    S.panel_label(ax_a, "a", x=-0.06, y=1.04)

    # (b) the exit map: P on the left exit, E at (4, 4); only `right` keeps the hold
    G = s.game
    draw_map(ax_b, G)
    ax_b.set_anchor("N")
    for i in sorted(G.exits):
        r, c = G.cells[i]
        ax_b.add_patch(Rectangle((c, r), 1, 1, facecolor=AXIS, edgecolor=SURFACE, lw=0.8, zorder=1.5))
        ax_b.text(c + 0.5, r - 0.25, "exit", ha="center", va="bottom", fontsize=6.3, color=INK2)
    ax_b.set_ylim(len(G.grid) + 0.05, -1.0)
    ax_b.plot([4.5, 8.5, 8.5], [4.5, 4.5, 1.05], color=INK2, lw=1.0, ls=(0, (2.5, 1.6)), zorder=3)
    ax_b.add_patch(FancyArrowPatch((8.5, 1.4), (8.5, 0.62), arrowstyle="-|>", mutation_scale=7, color=INK2, lw=1.0,
                                   zorder=3))
    ax_b.add_patch(FancyArrowPatch((0.75, 0.5), (1.85, 0.5), arrowstyle="-|>", mutation_scale=8, color=INK, lw=1.3,
                                   zorder=6))
    token(ax_b, (0, 0), "P")
    token(ax_b, (4, 4), "E")
    ax_b.set_title("Exit map: one safe move", loc="left", fontsize=8, pad=6)
    S.panel_label(ax_b, "b", x=-0.03, y=1.04)

    # (c, d) quiz
    yq = np.arange(len(rows))[::-1]
    for ax, role, letter, title in ((ax_c, "pursuer", "c", "Quiz: pursuer"), (ax_d, "evader", "d", "Evader")):
        ks = [p["k"] for p in quiz["positions"][role]]
        chance = float(np.mean([p["share_safe"] for p in quiz["positions"][role]]))
        ax.set_xlim(0, 1.04)
        ax.set_ylim(-1.0, len(rows) - 0.4)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axvline(chance, color=INK2, lw=0.8, ls=(0, (2.5, 1.6)), zorder=2)
        ax.text(chance + 0.03, -0.95, "random", ha="left", va="bottom", fontsize=6.3, color=INK2)
        for yi, (_, who, cond) in zip(yq, rows):
            safe = [answers[cond, role, k]["safe"] for k in ks]
            lo, hi = Q.wilson(sum(safe), len(safe))
            ax.plot([lo, hi], [yi, yi], color=COLOR[who], lw=1.3, zorder=3)
            S.dot(ax, np.mean(safe), yi, COLOR[who])
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, loc="left", fontsize=8)
        S.panel_label(ax, letter, x=-0.04, y=1.04)
    ax_c.set_yticks(yq, [r[0] for r in rows])
    plt.setp(ax_d.get_yticklabels(), visible=False)
    mid = (ax_c.get_position().x0 + ax_d.get_position().x1) / 2
    fig.text(mid, 0.02, "share of positions where the move played was safe (95% CI)", ha="center", fontsize=7,
             color=INK2)
    S.save(fig, MAIN / "fig7_supplementary")


FIGURES = {"1": fig1, "1c": lambda: fig1(compact=True), "2": fig2, "3": fig3, "4": fig4, "5": fig5,
           "5c": lambda: fig5(compact=True), "6": fig6, "7": fig7,
           "A1": figA1, "A2": figA2, "A3": figA3, "A4": figA4, "A5": figA5}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()
    S.setup()
    for key in args.only:
        print(f"figure {key}")
        FIGURES[key]()
