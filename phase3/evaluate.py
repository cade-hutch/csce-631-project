"""All metrics for one map, as a nested dict (so maps can be tabulated side by side)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from game import Game  # noqa: E402
from solver import capture_stats, exploitability, requires_mixing  # noqa: E402

ROLES = ("pursuer", "evader")


def one_step_loss(game: Game, V: np.ndarray, Q: np.ndarray, pi: np.ndarray, role: str) -> np.ndarray:
    """Per state: how much worse than V*(s) the state's strategy does against the worst reply, with the
    future valued at V*. Unlike distance to *our* minimax policy, it doesn't care which equilibrium you play."""
    if role == "pursuer":
        loss = V - np.einsum("sab,sa->sb", Q, pi).min(1)
    else:
        loss = np.einsum("sab,sb->sa", Q, pi).max(1) - V
    return np.round(loss, 6) + 0.0


def evaluate_map(game: Game, V, X, Y, start: int, policies: dict, horizon: int = 30) -> dict:
    """policies[role][name] -> (states, actions) array; must include "minimax" for both roles."""
    Q = game.q_values(V)
    max_expl = {"pursuer": V[start], "evader": 1 - V[start]}  # worst case: BR value 0 / 1
    mixed = requires_mixing(V, Q)
    out = {"num_cells": len(game.cells), "num_states": len(game.states), "value_start": V[start],
           "mixed_fraction": float((mixed["pursuer"] | mixed["evader"]).mean()),
           "mixed_fraction_by_role": {r: float(m.mean()) for r, m in mixed.items()},
           "policies": {}, "matchups": {}}

    for name in policies["pursuer"]:
        m = {}
        for role in ROLES:
            pi, mx = policies[role][name], mixed[role]
            e = np.round(exploitability(game, V, pi, role), 6) + 0.0
            loss = one_step_loss(game, V, Q, pi, role)
            top = pi.max(1)
            m[role] = {
                "expl_start": e[start], "expl_share": e[start] / max_expl[role], "expl_mean": e.mean(),
                "loss_all": loss.mean(), "loss_pure": loss[~mx].mean(), "loss_mixed": loss[mx].mean(),
                "top_prob_pure": top[~mx].mean(), "top_prob_mixed": top[mx].mean(),
                "pure_answers_pure": (top[~mx] >= 0.99).mean(), "pure_answers_mixed": (top[mx] >= 0.99).mean(),
            }
        # head-to-head against the equilibrium opponent
        m["pursuer"]["capture_vs_minimax"], m["pursuer"]["steps_vs_minimax"] = capture_stats(
            game, policies["pursuer"][name], Y, start, horizon)
        m["evader"]["captured_vs_minimax"], m["evader"]["steps_vs_minimax"] = capture_stats(
            game, X, policies["evader"][name], start, horizon)
        out["policies"][name] = m

    for pn in policies["pursuer"]:
        for en in policies["evader"]:
            cap, steps = capture_stats(game, policies["pursuer"][pn], policies["evader"][en], start, horizon)
            out["matchups"][f"{pn}_vs_{en}"] = {"capture_rate": cap, "mean_steps": steps}
    return out
