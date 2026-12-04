"""Every number the figures use: solved games, cached answers, and the saved result files. No API calls."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "phase2", ROOT / "phase3"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from agents import JevPlayer, LLMPlayer, cache_path, load_cache, policy_from_cache  # noqa: E402
from evaluate import one_step_loss  # noqa: E402
from game import Game, greedy_policy, random_policy  # noqa: E402
from maps import MAPS, start_cells  # noqa: E402
from solver import requires_mixing, shapley  # noqa: E402

GAMMA = 0.95
MAP_NAMES = list(MAPS)          # 5x5_pillars, 6x6_walls, 7x7_ring
ROLES = ("pursuer", "evader")


@lru_cache(None)
def solved(map_name: str, pursuer_moves: str = "8"):
    """(game, V*, X, Y, Q*, requires-mixing masks per role) for one map."""
    game = Game(MAPS[map_name], gamma=GAMMA, pursuer_moves=pursuer_moves)
    V, X, Y, _ = shapley(game)
    Q = game.q_values(V)
    return game, V, X, Y, Q, requires_mixing(V, Q)


def start_state(map_name: str) -> int:
    game = solved(map_name)[0]
    return game.state_of(*start_cells(game))


def _json(rel: str):
    path = ROOT / rel
    return json.loads(path.read_text()) if path.exists() else None


def phase3():
    return _json("phase3/results/summary.json")["maps"]


def state_bootstrap():
    return _json("uncertainty/results/state_bootstrap.json")["maps"]


def replicates(map_name: str, player: str = "llm"):
    """Metrics of each repeat run (`<player>-r1`, `-r2`, ...), or None if that map has no reruns."""
    rel = (f"uncertainty/results/replicates_{map_name}.json" if player == "llm"
           else f"uncertainty/results/replicates_{player}_{map_name}.json")
    return _json(rel)


def ablation():
    return _json("ablation/results/ablation_v2.json")["maps"]


def runs(map_name: str, player: str, role: str, key: str) -> list[float]:
    """One value per available run of the neutral prompt (phase-3 run first, then reruns)."""
    rep = replicates(map_name, player)
    if rep is None:
        return [phase3()[map_name]["policies"][player][role][key]]
    names = sorted(n for n in rep["metrics"] if n.startswith(f"{player}-r") and not n.endswith("-argmax"))
    return [rep["metrics"][n][role][key] for n in names]


@lru_cache(None)
def policies(map_name: str, role: str) -> dict:
    """Phase-3 policies for one map and role: minimax, LLM, Jev, greedy, random."""
    game, V, X, Y, Q, mixed = solved(map_name)
    out = {"minimax": X if role == "pursuer" else Y}
    for name, player in (("llm", LLMPlayer()), ("jev", JevPlayer())):
        out[name] = policy_from_cache(game, load_cache(cache_path(ROOT / "phase3" / "results", player, map_name)), role)
    out["greedy"] = greedy_policy(game, role)
    out["random"] = random_policy(game, role)
    return out


def losses(map_name: str, role: str, name: str) -> np.ndarray:
    game, V, X, Y, Q, mixed = solved(map_name)
    return one_step_loss(game, V, Q, policies(map_name, role)[name], role)


def bootstrap_mean_ci(x: np.ndarray, B: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (B, len(x)), dtype=np.int32)].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def agreement_counts(map_name: str) -> dict:
    """Per role and state type: (states whose top move is the same in every LLM run, states)."""
    rep = replicates(map_name, "llm")
    out = {}
    for role in ROLES:
        for kind in ("pure", "mixed"):
            a = rep["agreement"][role][kind]
            out[(role, kind)] = (round(a["same_top_move"] * a["n_states"]), a["n_states"])
    return out
