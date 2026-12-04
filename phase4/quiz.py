"""The exit-game position quiz: every player answers the same fixed positions, one question each, and every
answer is scored against the solver (the phase 2-3 method, applied to the exit game).

    python quiz.py --dry-run          # pick/load the positions, show one request per role, count the calls (no API)
    python quiz.py --baselines-only   # minimax / greedy / random on the positions (no API)
    python quiz.py --conditions jev,jev-hd,llm-none,llm-low,llm-low-hd --concurrency 8
    python quiz.py --summary          # re-print the summary from the saved answers (no API)

Positions (one set per role, saved in <out>/positions.json, so every condition and every rerun uses the same ones):
  pursuer  V* >= 0.999 (it can always hold), no mixing needed, some legal moves safe and some not
  evader   V* <  0.999 (it can force an escape), no mixing needed, some legal moves safe and some not
A move is safe if it keeps V* (within 0.02) against every reply. Each answer is scored `safe` (the move played was
safe; an error scores 0) and `safe_mass` (the probability on safe moves, for players that give probabilities).
Answers are appended to <out>/answers.jsonl as they arrive, and a rerun skips what is already answered.

Conditions: jev, llm-<effort> (none, minimal, low, medium, high, xhigh), each optionally with -hd (the prompt
with hints and distances). The prompt is the turns clock with a 30-turn limit and no memory.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from contextlib import AsyncExitStack
from datetime import datetime
from math import sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "real_time_viewer")]
from exit_players import PROMPT_VERSION, JevExit, LLMExit, Prompt  # noqa: E402  (also loads the API keys)

from exit_game import greedy_policy, random_policy  # noqa: E402
from exit_maps import MAPS  # noqa: E402
from game import ROLES  # noqa: E402
from rt_players import PROVIDERS  # noqa: E402
from solutions import load_or_solve  # noqa: E402
from solver_exits import requires_mixing  # noqa: E402

OUT = HERE / "results" / "quiz"
TOL = 0.02          # a move is safe if it keeps V* within this, against every reply
WON = 0.999         # V* at or above this: the pursuer can always hold
LIMIT = "30 turns"
CONDITIONS = ["jev", "jev-hd", "llm-none", "llm-low", "llm-low-hd"]
BASELINES = ["minimax", "greedy", "random"]
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
ROLE_TEXT = {"pursuer": "it can always hold, but some moves give that up",
             "evader": "it is winning, but some moves throw the escape away"}


class Solved:
    """A map's equilibrium, and per role which legal moves are safe in each state:
    safe[role][k, a] = move a is legal in state k and keeps V*(k) (within TOL) against every reply."""

    def __init__(self, map_name: str):
        self.map = map_name
        G, V, self.X, self.Y, _ = load_or_solve(map_name)
        self.game, self.V = G, V
        Q = G.q_values(V)  # (state, pursuer action, evader action); the pursuer maximizes
        self.mix = requires_mixing(V, Q)
        P, E = np.array(G.states).T
        self.legal = {"pursuer": G.legal["pursuer"][P], "evader": G.legal["evader"][E]}
        self.safe = {"pursuer": self.legal["pursuer"] & (Q.min(2) >= V[:, None] - TOL),
                     "evader": self.legal["evader"] & (Q.max(1) <= V[:, None] + TOL)}
        self._policies = {}

    def candidates(self, role: str) -> np.ndarray:
        """The states that qualify as quiz positions for `role`."""
        winning = self.V >= WON if role == "pursuer" else self.V < WON
        unsafe = self.legal[role] & ~self.safe[role]
        return np.flatnonzero(winning & ~self.mix[role] & self.safe[role].any(1) & unsafe.any(1))

    def policy(self, name: str, role: str) -> np.ndarray:
        if (name, role) not in self._policies:
            self._policies[name, role] = {"minimax": lambda: self.X if role == "pursuer" else self.Y,
                                          "greedy": lambda: greedy_policy(self.game, role),
                                          "random": lambda: random_policy(self.game, role)}[name]()
        return self._policies[name, role]


# ----------------------------------------------------------------------------- positions


def tags(s: Solved, role: str, k: int) -> dict:
    G = s.game
    p, e = G.states[k]
    names, safe, legal = G.actions[role], s.safe[role][k], s.legal[role][k]
    return {"k": int(k), "pursuer": list(G.cells[p]), "evader": list(G.cells[e]),
            "pursuer_on_exit": p in G.exits, "distance": int(G.dist["pursuer"][p, e]),
            "share_safe": float(safe.sum() / legal.sum()), "V": float(s.V[k]),
            "safe_moves": [n for n, ok in zip(names, safe) if ok],
            "unsafe_moves": [n for n, ok, lg in zip(names, safe, legal) if lg and not ok]}


def pick_positions(s: Solved, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    quiz = {"map": s.map, "n": n, "seed": seed, "tol": TOL, "qualifying": {}, "positions": {}}
    for role in ROLES:
        cand = s.candidates(role)
        quiz["qualifying"][role] = len(cand)
        quiz["positions"][role] = [tags(s, role, k) for k in np.sort(rng.choice(cand, min(n, len(cand)), replace=False))]
    return quiz


def load_or_pick(s: Solved, n: int, seed: int, out: Path) -> dict:
    """The saved position set in `out`, or a new one. Refuses a saved set made with other settings."""
    counts = {r: len(s.candidates(r)) for r in ROLES}
    print(f"{s.map}: {counts['pursuer']:,} pursuer and {counts['evader']:,} evader positions qualify "
          f"(of {len(s.game.states):,} states)")
    path = out / "positions.json"
    if path.exists():
        quiz = json.loads(path.read_text())
        want = {"map": s.map, "n": n, "seed": seed, "tol": TOL}
        have = {key: quiz.get(key) for key in want}
        if have != want:
            raise SystemExit(f"{path} holds another position set ({have}), not {want}.\n"
                             "Use --out DIR for a separate quiz, or remove that folder.")
        for role in ROLES:
            cand = set(s.candidates(role).tolist())
            for pos in quiz["positions"][role]:
                if s.game.state_of(tuple(pos["pursuer"]), tuple(pos["evader"])) != pos["k"] or pos["k"] not in cand:
                    raise SystemExit(f"{path}: {role} position {pos['k']} no longer qualifies "
                                     "(the definitions or the solution changed)")
        return quiz
    quiz = pick_positions(s, n, seed)
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(quiz, indent=1))
    print(f"saved {n} positions per role to {path}")
    return quiz


# ----------------------------------------------------------------------------- players and scoring


def parse_condition(name: str) -> tuple[str, str | None, bool]:
    """'llm-low-hd' -> ('llm', 'low', True): player, reasoning effort, hints and distances."""
    base, hd = (name[:-3], True) if name.endswith("-hd") else (name, False)
    if base == "jev":
        return "jev", None, hd
    if base.startswith("llm-") and base[4:] in EFFORTS:
        return "llm", base[4:], hd
    raise SystemExit(f"unknown condition {name!r}: use jev or llm-<{'|'.join(EFFORTS)}>, optionally with -hd")


def make_player(cond: str, provider: str = "openai", model: str = "gpt-5.4-nano"):
    kind, effort, hd = parse_condition(cond)
    prompt = Prompt("turns", LIMIT, memory=0, hints=hd, distances=hd)
    if kind == "jev":
        return JevExit(prompt)
    return LLMExit(prompt, "move", provider=provider, model=model, base_url=None, max_tokens=None,
                   reasoning_effort=effort)


def rng_for(seed: int, role: str, k: int):
    """A fixed rng per question, so sampled moves don't depend on the order answers arrive in."""
    return np.random.default_rng([seed, ROLES.index(role), int(k)])


def score(s: Solved, role: str, k: int, a: int, probs: dict | None = None) -> tuple[int, float]:
    """(safe, safe_mass): whether move a is safe, and the probability on safe moves (= safe without probs)."""
    safe = s.safe[role][k]
    hit = int(safe[a])
    if not probs:
        return hit, float(hit)
    names = s.game.actions[role]
    return hit, float(sum(p for name, p in probs.items() if safe[names.index(name)]))


async def ask(player, s: Solved, cond: str, role: str, pos: dict, seed: int) -> dict:
    """One question, asked again once if the call fails. A failed call or an unusable reply scores 0."""
    G, k = s.game, pos["k"]
    for _attempt in range(2):
        try:
            a, info = await player.decide(G, k, role, rng_for(seed, role, k))
            break
        except Exception as exc:  # noqa: BLE001  (record it and go on; the type and status only, never the message)
            status = getattr(exc, "status_code", None)
            a, info = None, {"error": f"call failed: {type(exc).__name__}" + (f" {status}" if status else ""),
                             "failed": True}
    error = info.get("error")
    safe, mass = (0, 0.0) if error else score(s, role, k, a, info.get("probs"))
    return {"condition": cond, "role": role, "k": k, "pursuer": pos["pursuer"], "evader": pos["evader"],
            "move": None if error else G.actions[role][a], "safe": safe, "safe_mass": mass,
            "probs": info.get("probs"), "latency": info.get("latency"), "error": error,
            "failed": bool(info.get("failed")), "reply": info.get("reply"), "model": info.get("model"),
            "player": player.label, "version": PROMPT_VERSION, "when": datetime.now().isoformat(timespec="seconds")}


# ----------------------------------------------------------------------------- running and caching


def load_answers(path: Path) -> dict:
    """(condition, role, k) -> answer. A later line replaces an earlier one (that is how a retry lands)."""
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {(r["condition"], r["role"], r["k"]): r for r in rows}


def check_cache(answers: dict, players: dict):
    """Refuse to add answers to a condition whose saved answers came from another model or prompt version."""
    for cond, player in players.items():
        old = {(r.get("player"), r.get("version")) for r in answers.values() if r["condition"] == cond}
        if old - {(player.label, PROMPT_VERSION)}:
            raise SystemExit(f"{cond}: the saved answers came from {sorted(old)}, not "
                             f"{(player.label, PROMPT_VERSION)}. Use --out DIR for a separate quiz.")


def pending(players: dict, quiz: dict, answers: dict, retry_failed: bool = False) -> dict:
    """condition -> the (role, position) pairs still to ask."""
    def needed(cond, role, pos):
        old = answers.get((cond, role, pos["k"]))
        return old is None or (retry_failed and old.get("failed"))
    return {c: [(r, pos) for r in ROLES for pos in quiz["positions"][r] if needed(c, r, pos)] for c in players}


async def ask_all(players: dict, todo: dict, s: Solved, path: Path, seed: int, concurrency: int) -> int:
    """Ask every pending question, at most `concurrency` at a time; each answer is saved as it arrives."""
    sem = asyncio.Semaphore(concurrency)
    total = sum(map(len, todo.values()))
    done = errors = 0
    async with AsyncExitStack() as stack:
        opened = {c: await stack.enter_async_context(players[c]) for c, items in todo.items() if items}
        with path.open("a") as f:
            async def one(cond, role, pos):
                nonlocal done, errors
                async with sem:
                    rec = await ask(opened[cond], s, cond, role, pos, seed)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done += 1
                if rec["error"]:
                    errors += 1
                    print(f"\n{cond} {role} k={rec['k']}: {rec['error']}")
                print(f"\r{done}/{total} answered, {errors} errors", end="", flush=True)

            await asyncio.gather(*(one(c, r, pos) for c, items in todo.items() for r, pos in items))
    if total:
        print()
    return total


def run(players: dict, s: Solved, quiz: dict, out: Path, seed: int = 0, concurrency: int = 8,
        retry_failed: bool = False) -> tuple[int, str]:
    """Ask what isn't answered yet, then save and return the summary. Returns (questions asked, summary)."""
    path = out / "answers.jsonl"
    answers = load_answers(path)
    check_cache(answers, players)
    todo = pending(players, quiz, answers, retry_failed)
    asked = asyncio.run(ask_all(players, todo, s, path, seed, concurrency)) if any(todo.values()) else 0
    text = summary(s, quiz, load_answers(path), seed)
    (out / "summary.txt").write_text(text + "\n")
    return asked, text


# ----------------------------------------------------------------------------- summary


def baseline_answers(s: Solved, quiz: dict, seed: int) -> dict:
    """minimax / greedy / random from their policy tables, scored like the players (moves drawn with rng_for)."""
    out = {}
    for name in BASELINES:
        for role in ROLES:
            pi = s.policy(name, role)
            for pos in quiz["positions"][role]:
                k = pos["k"]
                a = int(rng_for(seed, role, k).choice(pi.shape[1], p=pi[k]))
                out[name, role, k] = {"condition": name, "role": role, "k": k, "safe": int(s.safe[role][k, a]),
                                      "safe_mass": float(pi[k] @ s.safe[role][k]), "latency": None, "error": None}
    return out


def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = x / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def summary(s: Solved, quiz: dict, answers: dict, seed: int) -> str:
    rows = {**baseline_answers(s, quiz, seed), **answers}
    found = {c for c, _, _ in answers}
    conds = BASELINES + [c for c in CONDITIONS if c in found] + sorted(found - set(CONDITIONS))
    q, P = quiz["qualifying"], quiz["positions"]
    lines = [f"Exit-game quiz on {quiz['map']} (seed {quiz['seed']}, prompt version {PROMPT_VERSION}): "
             f"{len(P['pursuer'])} of {q['pursuer']:,} pursuer and {len(P['evader'])} of {q['evader']:,} evader positions.",
             f"A move is safe if it keeps V* (within {TOL}) against every reply. safe: the move played was safe (an error",
             "scores 0), with a 95% Wilson interval. safe_mass: the probability on safe moves (= safe for a player that",
             "names one move). random: the share of legal moves that are safe, on the positions answered."]

    def answered(cond, positions):
        return [(rows[cond, r, p["k"]], p) for r, p in positions if (cond, r, p["k"]) in rows]

    for role in ROLES:
        lines += ["", f"{role} ({ROLE_TEXT[role]})",
                  f"{'condition':<13}{'n':>3}{'safe':>8}  {'95% CI':<14}{'safe_mass':>10}{'random':>8}"
                  f"{'errors':>8}{'latency':>9}  model"]
        for c in conds:
            got = answered(c, [(role, p) for p in P[role]])
            if not got:
                continue
            n, x = len(got), sum(r["safe"] for r, _ in got)
            lo, hi = wilson(x, n)
            lats = [r["latency"] for r, _ in got if r.get("latency") is not None]
            models = Counter(r.get("model") for r, _ in got if r.get("model"))
            lines.append(f"{c:<13}{n:>3}{x / n:>8.3f}  [{lo:.3f}, {hi:.3f}]{np.mean([r['safe_mass'] for r, _ in got]):>10.3f}"
                         f"{np.mean([p['share_safe'] for _, p in got]):>8.3f}{sum(bool(r['error']) for r, _ in got):>8}"
                         f"{(f'{np.median(lats):.2f}s' if lats else '-'):>9}  {models.most_common(1)[0][0] if models else '-'}")

    groups = [("on an exit", [("pursuer", p) for p in P["pursuer"] if p["pursuer_on_exit"]]),
              ("off the exits", [("pursuer", p) for p in P["pursuer"] if not p["pursuer_on_exit"]])]
    lines += ["", "pursuer, by where it stands (share of safe moves, n)",
              f"{'condition':<13}" + "".join(f"{name:>16}" for name, _ in groups)]

    def cell(vals):
        return f"{np.mean(vals):.2f} (n={len(vals)})" if vals else "-"

    lines.append(f"{'share safe':<13}" + "".join(f"{cell([p['share_safe'] for _, p in g]):>16}" for _, g in groups))
    for c in conds:
        if any(answered(c, g) for _, g in groups):
            lines.append(f"{c:<13}" + "".join(f"{cell([r['safe'] for r, _ in answered(c, g)]):>16}" for _, g in groups))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- dry run


def show_request(player, s: Solved, role: str, pos: dict):
    G, k = s.game, pos["k"]
    print(f"\n=== sample {role} question (k={k}): pursuer {tuple(pos['pursuer'])}, evader {tuple(pos['evader'])}, "
          f"V* {pos['V']:.3f}; safe: {', '.join(pos['safe_moves'])}; unsafe: {', '.join(pos['unsafe_moves'])} ===")
    if isinstance(player, LLMExit):
        kwargs, _ = player.request(G, k, role)
        for m in kwargs["messages"]:
            print(f"--- {m['role']} message ---\n{m['content']}")
        print("--- settings ---\n" + json.dumps({key: v for key, v in kwargs.items() if key != "messages"}))
    else:
        state, instructions, criteria = player.prompt.question(G, k, role)
        print(f"--- state ---\n{json.dumps(state, indent=2)}\n--- instructions ---\n{instructions}\n--- criteria ---")
        print("\n".join(f"{name}: {desc}" for name, desc in criteria.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default="9x7_top", choices=sorted(MAPS))
    ap.add_argument("--n", type=int, default=40, help="positions per role (default 40)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conditions", default=",".join(CONDITIONS), help=f"default {','.join(CONDITIONS)}")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--llm-model", default="gpt-5.4-nano")
    ap.add_argument("--llm-provider", default="openai", choices=sorted(PROVIDERS))
    ap.add_argument("--out", type=Path, default=OUT, help="folder for positions, answers and summary")
    ap.add_argument("--retry-failed", action="store_true", help="ask again where a call failed (not a bad reply)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="show sample requests and the call count; no API")
    mode.add_argument("--baselines-only", action="store_true", help="minimax / greedy / random only; no API")
    mode.add_argument("--summary", action="store_true", help="re-print the summary from saved answers; no API")
    args = ap.parse_args(argv)

    s = Solved(args.map)
    quiz = load_or_pick(s, args.n, args.seed, args.out)
    if args.baselines_only or args.summary:
        answers = load_answers(args.out / "answers.jsonl") if args.summary else {}
        text = summary(s, quiz, answers, args.seed)
        print("\n" + text)
        if args.summary:
            (args.out / "summary.txt").write_text(text + "\n")
        return

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    players = {c: make_player(c, args.llm_provider, args.llm_model) for c in conds}
    if args.dry_run:
        for role in ROLES:
            show_request(players[conds[0]], s, role, quiz["positions"][role][0])
        answers = load_answers(args.out / "answers.jsonl")
        check_cache(answers, players)
        todo = pending(players, quiz, answers, args.retry_failed)
        by_kind = Counter()
        for c, items in todo.items():
            by_kind[parse_condition(c)[0]] += len(items)
        print(f"\nsample prompt: {conds[0]}. Calls to make: {sum(by_kind.values())} "
              f"(Jev {by_kind['jev']}, LLM {by_kind['llm']}; "
              + ", ".join(f"{c} {len(items)}" for c, items in todo.items()) + ")")
        return

    asked, text = run(players, s, quiz, args.out, args.seed, args.concurrency, args.retry_failed)
    print(f"\nasked {asked} questions; answers in {args.out / 'answers.jsonl'}\n\n{text}")


if __name__ == "__main__":
    main()
