"""Bootstrap confidence intervals over states for the per-state comparisons (no API calls).

    python state_bootstrap.py                # all maps, ~1 min

1. Does a player randomize more where the equilibrium must mix? Gap = mean top-move probability in
   states with a pure equilibrium minus in states that require mixing ("requires mixing" = no single
   move guarantees V*(s)). Minimax's gap is the reference (~0.3). 95% CI from a stratified bootstrap
   over states; p-value from a permutation test of the pure/mixed labels.
2. One-step loss head-to-head (LLM vs Jev, LLM vs greedy): paired bootstrap over states of the mean
   difference.

What this measures: how much a summary over states depends on which states happen to be in the map,
treating states as exchangeable (they aren't fully independent: neighboring positions are similar).
It does NOT measure the LLM's answer-to-answer randomness; run_replicates.py does that.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "phase2", ROOT / "phase3"):
    sys.path.insert(0, str(p))
from agents import JevPlayer, LLMPlayer, cache_path, load_cache, policy_from_cache  # noqa: E402
from evaluate import ROLES, one_step_loss  # noqa: E402
from game import Game, greedy_policy, random_policy  # noqa: E402
from maps import MAPS  # noqa: E402
from solver import requires_mixing, shapley  # noqa: E402

GAMMA, PURSUER_MOVES = 0.95, "8"
B, SEED = 10_000, 0
rng = np.random.default_rng(SEED)


def boot_mean(x: np.ndarray) -> np.ndarray:
    """B bootstrap means of x."""
    return x[rng.integers(0, len(x), (B, len(x)), dtype=np.int32)].mean(1)


def ci(samples: np.ndarray) -> list[float]:
    return np.percentile(samples, [2.5, 97.5]).tolist()


def perm_p(x: np.ndarray, mask: np.ndarray) -> float:
    """Two-sided permutation p-value for mean(x[~mask]) - mean(x[mask])."""
    obs = x[~mask].mean() - x[mask].mean()
    m, n = mask.sum(), len(x)
    idx = np.argsort(rng.random((B, n)), 1)[:, :m]       # B random "mixed" sets of the same size
    mixed_mean = x[idx].mean(1)
    diffs = (x.sum() - mixed_mean * m) / (n - m) - mixed_mean
    return float(((np.abs(diffs) >= abs(obs) - 1e-12).sum() + 1) / (B + 1))


out = {"B": B, "seed": SEED, "maps": {}}
for map_name, layout in MAPS.items():
    game = Game(layout, gamma=GAMMA, pursuer_moves=PURSUER_MOVES)
    V, X, Y, _ = shapley(game)
    Q = game.q_values(V)
    mixed = requires_mixing(V, Q)
    caches = {n: load_cache(cache_path(ROOT / "phase3" / "results", p, map_name))
              for n, p in (("jev", JevPlayer()), ("llm", LLMPlayer()))}
    pol = {role: {"minimax": X if role == "pursuer" else Y,
                  **{n: policy_from_cache(game, c, role) for n, c in caches.items()},
                  "greedy": greedy_policy(game, role), "random": random_policy(game, role)} for role in ROLES}

    res = out["maps"][map_name] = {"gap": {}, "loss_diff": {}}
    print(f"\n== {map_name}: states requiring mixing: pursuer {mixed['pursuer'].sum()}/{len(game.states)}, "
          f"evader {mixed['evader'].sum()}/{len(game.states)}")
    print(f"  top-move probability     {'pure':>6} {'mixed':>6} {'gap':>7}  {'95% CI':<17} {'perm p':>7}"
          f"  {'gap / minimax gap':>17}")
    for role in ROLES:
        mx = mixed[role]
        ref = None
        for name in ("minimax", "jev", "llm"):
            top = pol[role][name].max(1)
            gap = top[~mx].mean() - top[mx].mean()
            gap_ci = ci(boot_mean(top[~mx]) - boot_mean(top[mx]))
            p = perm_p(top, mx)
            ref = gap if name == "minimax" else ref
            rel = gap / ref
            res["gap"][f"{role}/{name}"] = {"pure": top[~mx].mean(), "mixed": top[mx].mean(), "gap": gap,
                                            "ci": gap_ci, "perm_p": p, "share_of_minimax_gap": rel}
            print(f"  {role:<8} {name:<15} {top[~mx].mean():6.3f} {top[mx].mean():6.3f} {gap:+7.3f}  "
                  f"[{gap_ci[0]:+.3f}, {gap_ci[1]:+.3f}]  {p:7.4f}  {rel:17.0%}")

    print(f"  one-step loss, mean diff {'A':>8} {'B':>8} {'A - B':>8}  {'95% CI (paired)':<19}")
    for role in ROLES:
        loss = {n: one_step_loss(game, V, Q, pol[role][n], role) for n in ("jev", "llm", "greedy")}
        for a, b in (("llm", "jev"), ("llm", "greedy")):
            d = loss[a] - loss[b]
            d_ci = ci(boot_mean(d))
            res["loss_diff"][f"{role}/{a}-{b}"] = {"a": loss[a].mean(), "b": loss[b].mean(), "diff": d.mean(),
                                                   "ci": d_ci}
            print(f"  {role:<8} {a + ' - ' + b:<15} {loss[a].mean():8.4f} {loss[b].mean():8.4f} {d.mean():+8.4f}"
                  f"  [{d_ci[0]:+.4f}, {d_ci[1]:+.4f}]")

(HERE / "results").mkdir(exist_ok=True)
path = HERE / "results" / "state_bootstrap.json"
path.write_text(json.dumps(out, indent=2, default=float))
print(f"\nsaved {path.relative_to(HERE)}")
