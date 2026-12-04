"""Players for the exit game (phase4): the real-time demo's Jev / chat-LLM / control players, with rules
that describe the exits.

Every player has `async decide(game, k, role, rng) -> (action index, info)`. info["latency"] is always
there; info["probs"] (move name -> probability) is there whenever the player has a distribution (Jev, the
LLM in probs mode, minimax/greedy/random), so the log can be compared with the equilibrium afterwards.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "phase4"), str(ROOT / "real_time_demo")]
from rt_players import LLM_REPLY, ChatLLMLive, ControlPlayer  # noqa: E402,F401  (loads phase2/.env)

from agents import build_question, fmt  # noqa: E402  (phase2, path set up by rt_players)
from exit_game import greedy_policy, random_policy  # noqa: E402

RULES = """\
You are the {role} in a two-player pursuit-and-escape game on a grid.

- Cells are (row, col), zero-indexed: (0, 0) is the top-left cell, row grows downward, col grows rightward.
- In `map`, '#' is a wall, '.' is open, 'X' is an exit, 'P' is the pursuer and 'E' is the evader.
- {timing}
- The pursuer can stay or move one cell {pursuer_moves}.
  The evader can stay or move one cell up, down, left, or right.
  Nobody can move into a wall or off the grid. The pursuer may stand on an exit.
- The evader is caught if both players are on the same cell{swap}.
- The evader escapes if it reaches an exit without being caught there.
- Either one ends the game. If the evader has not escaped after {limit}, the pursuer wins.
- The evader wants to escape. The pursuer wants to stop it.{extra}

Which move should you make {now}?"""

MEMORY_RULE = {
    "real": ("- `your_last_moves` and `opponent_last_moves` are each player's last {n} moves, oldest first, with "
             "how long ago each happened."),
    "turns": "- `your_last_moves` and `opponent_last_moves` are each player's moves in the last {n} turns, oldest first.",
}
HINTS_RULE = "- In the available moves, 'next to' a player means one pursuer move away from it."
DISTANCES_RULE = ("- `moves_to_each_exit` gives, for each exit, the fewest moves you and your opponent need to reach "
                  "it from where you each are now, going around walls.{tie}")
DISTANCES_TIE = {"turns": " If you both reach an exit on the same turn, the evader is caught there.", "real": ""}

# 1: the first exit prompt. 2: the pursuer's goal no longer says "by catching it or by guarding the exits".
# 3: with --distances on the turns clock, the distances line also says a tie on an exit is a capture.
PROMPT_VERSION = 3

TIMING = {
    "turns": "Each turn both players choose a move at the same time. Neither sees the other's choice before moving.",
    "real": ("There are no turns. Each player moves one cell as soon as it decides, then decides again, so the "
             "faster you decide, the more often you move. Your opponent may move while you are deciding."),
}

PROBS_REPLY = "\n\nGive a probability for each available move. The probabilities must sum to 1."

API_PLAYERS = ["jev", "jev-argmax", "llm"]
TABLE_PLAYERS = ["minimax", "greedy", "random"]
CONTROL_PLAYERS = ["still", "wander"]
ALL_PLAYERS = API_PLAYERS + TABLE_PLAYERS + CONTROL_PLAYERS


class Prompt:
    """The question a model sees: phase 2's state and move list, plus the exits.

    memory > 0: the state also lists both players' last `memory` played moves, read from `self.match`
    (view.py points it at the current ExitMatch; before a game it is None and the lists are empty).
    hints: an exit with the pursuer on it is marked in `exits`, and a move is marked when it lands on the
    opponent's cell or next to it (one pursuer move away).
    distances: the state also gives each player's fewest moves to each exit (walls counted)."""

    def __init__(self, clock: str, limit: str, memory: int = 0, hints: bool = False, distances: bool = False):
        self.clock, self.limit, self.memory, self.hints, self.distances = clock, limit, memory, hints, distances
        self.match = None

    def rules(self, game, role: str) -> str:
        pm = ("in any of 8 directions (including diagonals)" if len(game.actions["pursuer"]) == 9
              else "up, down, left, or right")
        extra = ("\n" + MEMORY_RULE[self.clock].format(n=self.memory) if self.memory else "") + \
                ("\n" + HINTS_RULE if self.hints else "") + ("\n" + DISTANCES_RULE.format(tie=DISTANCES_TIE[self.clock]) if self.distances else "")
        return RULES.format(role=role, timing=TIMING[self.clock], pursuer_moves=pm, limit=self.limit,
                            swap=", or if they swap cells" if self.clock == "turns" else "",
                            now="this turn" if self.clock == "turns" else "now", extra=extra)

    def last_moves(self, role: str) -> list[str]:
        if self.match is None:
            return []
        now = time.monotonic() - self.match.started
        out = []
        for h in self.match.history[role][-self.memory:]:
            text = f"{h['move']} {'at' if h['move'] == 'stay' else 'to'} {fmt(h['to'])}"
            out.append(text + (f", {now - h['t']:.1f} s ago" if self.clock == "real" else ""))
        return out

    def question(self, game, k: int, role: str) -> tuple[dict, str, dict[str, str]]:
        state, _, criteria = build_question(game, k, role)
        p, e = game.states[k]
        me, opp = (p, e) if role == "pursuer" else (e, p)
        state["exits"] = [fmt(game.cells[i]) for i in sorted(game.exits)]
        if self.hints and p in game.exits:
            who = "you are" if role == "pursuer" else "the pursuer is"
            state["exits"] = [x + f", {who} standing on it" if x == fmt(game.cells[p]) else x
                              for x in state["exits"]]
        if self.distances:
            d_me, d_opp = (game.dist["pursuer"], game.dist["evader"]) if role == "pursuer" else \
                          (game.dist["evader"], game.dist["pursuer"])
            state["moves_to_each_exit"] = {fmt(game.cells[x]): {"you": int(d_me[me, x]), "opponent": int(d_opp[opp, x])}
                                           for x in sorted(game.exits)}
        if self.memory:
            other = "evader" if role == "pursuer" else "pursuer"
            state["your_last_moves"] = self.last_moves(role)
            state["opponent_last_moves"] = self.last_moves(other)
        reach = game.move["pursuer"]
        for a, name in enumerate(game.actions[role]):
            if name not in criteria:
                continue
            dest = int(game.move[role][me, a])
            notes = []
            if dest in game.exits:
                notes.append("an exit")
            if self.hints:
                opp_name = "the evader" if role == "pursuer" else "the pursuer"
                near = e in reach[dest] if role == "pursuer" else dest in reach[p]
                if dest == opp:
                    notes.append(f"where {opp_name} is")
                elif near:
                    notes.append(f"next to {opp_name}")
            if notes:
                criteria[name] = criteria[name].rstrip(".") + ", " + ", ".join(notes) + "."
        return state, self.rules(game, role), criteria


def _sample(names: list[str], probs: dict, rng, argmax: bool = False) -> tuple[str, dict]:
    p = np.clip([float(probs.get(n, 0.0)) for n in names], 0, None)
    p = p / p.sum() if p.sum() > 0 else np.full(len(names), 1 / len(names))
    i = int(np.argmax(p)) if argmax else int(rng.choice(len(names), p=p))
    return names[i], {n: round(float(x), 4) for n, x in zip(names, p)}


class JevExit:
    """TypeSafe Jev: one Choice over the legal moves; plays a move drawn from its probabilities
    (or the top one with argmax)."""

    def __init__(self, prompt: Prompt, argmax: bool = False):
        self.prompt, self.argmax = prompt, argmax
        self.label = "jev" + (" argmax" if argmax else "")
        self.latency_desc = "live API"

    async def __aenter__(self):
        from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

        self.client = AsyncTypeSafeClient(retry=RetryPolicy(max_retries=2))
        return self

    async def __aexit__(self, *exc):
        await self.client.aclose()

    async def decide(self, game, k, role, rng):
        from typesafe_sdk import Choice

        state, instructions, criteria = self.prompt.question(game, k, role)
        t0 = time.monotonic()
        resp = await self.client.system_one(
            state=state, questions={"move": Choice(instructions=instructions, criteria=criteria)})
        latency = time.monotonic() - t0
        name, probs = _sample(list(criteria), resp.choices["move"].probabilities, rng, self.argmax)
        return game.actions[role].index(name), {"latency": latency, "probs": probs, "model": resp.model}


class LLMExit(ChatLLMLive):
    """An OpenAI-compatible chat model. output="move": reply with one move name (fastest).
    output="probs": a probability per move through a strict JSON schema (like the phase 2-3 study);
    plays a move drawn from them. An unusable reply counts as 'stay' and is recorded as an error."""

    def __init__(self, prompt: Prompt, output: str = "move", **kw):
        super().__init__(**kw)
        self.prompt, self.output = prompt, output
        self.label = f"{self.model}" + (f" ({self.reasoning_effort})" if self.reasoning_effort else "") + \
                     (", probs" if output == "probs" else "")

    def request(self, game, k, role):
        state, instructions, criteria = self.prompt.question(game, k, role)
        moves = "\n".join(f"- {name}: {desc}" for name, desc in criteria.items())
        kwargs = {"model": self.model, "messages": [
            {"role": "system", "content": instructions + (LLM_REPLY if self.output == "move" else PROBS_REPLY)},
            {"role": "user", "content": f"State:\n{json.dumps(state, indent=2)}\n\nAvailable moves:\n{moves}"}]}
        if self.output == "probs":
            schema = {"type": "object", "properties": {n: {"type": "number"} for n in criteria},
                      "required": list(criteria), "additionalProperties": False}
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "move_probabilities", "schema": schema, "strict": True}}
        if self.max_tokens:
            kwargs["max_completion_tokens"] = self.max_tokens
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs, list(criteria)

    async def decide(self, game, k, role, rng):
        if self.output == "move":
            return await super().decide(game, k, role, rng)
        kwargs, options = self.request(game, k, role)
        t0 = time.monotonic()
        resp = await self.client.chat.completions.create(**kwargs)
        latency = time.monotonic() - t0
        text = resp.choices[0].message.content or ""
        info = {"latency": latency, "model": resp.model}
        try:
            raw = json.loads(text)
            name, info["probs"] = _sample(options, {n: raw.get(n, 0.0) for n in options}, rng)
        except (ValueError, TypeError, AttributeError):
            info["error"] = f"unusable reply {text[:40]!r}"
            name = "stay"
        return game.actions[role].index(name), info


class TableExit:
    """minimax / greedy / random: a policy table, plus a fixed think time so it can play in real time."""

    def __init__(self, label: str, policy: np.ndarray, latency: float):
        self.label, self.policy, self.latency = label, policy, latency
        self.latency_desc = f"{latency:g}s fixed"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def decide(self, game, k, role, rng):
        import asyncio

        await asyncio.sleep(self.latency)
        names = game.actions[role]
        a = int(rng.choice(len(names), p=self.policy[k]))
        probs = {n: round(float(p), 4) for n, p in zip(names, self.policy[k]) if p > 1e-6}
        return a, {"latency": self.latency, "probs": probs}


def make_player(spec: str, role: str, game, X, Y, prompt: Prompt, args):
    if spec in ("jev", "jev-argmax"):
        return JevExit(prompt, argmax=spec == "jev-argmax")
    if spec == "llm":
        return LLMExit(prompt, args.llm_output, provider=args.llm_provider, model=args.llm_model,
                       base_url=args.llm_base_url, max_tokens=args.max_tokens,
                       reasoning_effort=None if args.reasoning_effort == "default" else args.reasoning_effort)
    if spec in CONTROL_PLAYERS:
        return ControlPlayer(spec, args.bot_latency)
    policy = {"minimax": lambda: X if role == "pursuer" else Y,
              "greedy": lambda: greedy_policy(game, role),
              "random": lambda: random_policy(game, role)}[spec]()
    return TableExit(spec, policy, args.bot_latency)
