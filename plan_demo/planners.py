"""Evaders that act on multi-move plans: one decision is a sequence of up to K moves.

- LLMPlanner: an OpenAI-compatible chat model (it reuses the real-time demo's ChatLLMLive connection code)
  asked for a comma-separated sequence of moves.
- RandomPlanner: a no-intelligence control with the same timing: it "thinks" for a fixed time, then returns
  random legal moves (kind="random") or stays put (kind="still").

Every planner has `async plan(game, k, role, rng) -> (list of action indices, info)`; info["latency"] is the
thinking time. State k is the position the plan starts from.
"""

import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "real_time_demo")]
from rt_players import ChatLLMLive, build_question  # noqa: E402  (also puts phases 1-3 on the path)

PLAN_RULES = """\
You are the evader in a two-player pursuit-evasion game on a grid, played in real time.

- Cells are (row, col), zero-indexed: (0, 0) is the top-left cell, row grows downward, col grows rightward.
- In `map`, '#' is a wall, '.' is open, 'P' is the pursuer and 'E' is you, the evader.
- The pursuer moves continuously, one cell at a time in any of 8 directions (including diagonals), about one
  move every {pursuer_rate:g} s. It keeps moving while you plan.
- You move by plans. Each plan is a sequence of up to {plan_len} moves, carried out one every {step:g} s, in order.
  {mode_rule}
- Your moves: stay, up, down, left, right. A move into a wall or off the grid leaves you where you are.
- You are caught as soon as you and the pursuer are on the same cell. Avoid capture for as long as possible.

Plan your next moves."""

MODE_RULES = {
    "think-then-act": "You stand still while you plan, and you plan again only after the whole sequence is done.",
    "pipeline": ("You plan your next sequence while the current one is being carried out, so `your_position` is "
                 "where your current sequence will leave you. The pursuer is shown where it is now."),
}

PLAN_REPLY = "\n\nReply with only the moves, in order, separated by commas (for example: up, up, left). Nothing else."


def parse_plan(text: str, names: list[str], plan_len: int) -> list[str]:
    """The legal move names in a reply, in order, at most plan_len. Other words are ignored."""
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower())
    return [t for t in tokens if t in names][:plan_len]


class LLMPlanner(ChatLLMLive):
    """Asks for a sequence of up to plan_len moves. A reply with no legal move counts as one 'stay' (an error)."""

    def __init__(self, provider: str, model: str, plan_len: int, step_time: float, mode: str,
                 pursuer_rate: float = 0.1, base_url=None, max_tokens=None, reasoning_effort=None, http_client=None):
        super().__init__(provider, model, base_url, max_tokens, reasoning_effort, http_client)
        self.plan_len, self.step_time, self.mode, self.pursuer_rate = plan_len, step_time, mode, pursuer_rate
        self.label = f"{model} ({provider})"
        self.latency_desc = f"live API, plans of {plan_len}"

    def plan_request(self, game, k, role) -> dict:
        state, _, criteria = build_question(game, k, role)
        first = "\n".join(f"- {name}: {desc}" for name, desc in criteria.items())
        rules = PLAN_RULES.format(pursuer_rate=self.pursuer_rate, plan_len=self.plan_len, step=self.step_time,
                                  mode_rule=MODE_RULES[self.mode])
        kwargs = {"model": self.model, "messages": [
            {"role": "system", "content": rules + PLAN_REPLY},
            {"role": "user", "content": f"State:\n{json.dumps(state, indent=2)}\n\nYour first move can be:\n{first}"}]}
        if self.max_tokens:
            kwargs["max_completion_tokens"] = self.max_tokens
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs

    async def plan(self, game, k, role, rng):
        names = game.actions[role]
        t0 = time.monotonic()
        resp = await self.client.chat.completions.create(**self.plan_request(game, k, role))
        latency = time.monotonic() - t0
        text = resp.choices[0].message.content or ""
        moves = parse_plan(text, names, self.plan_len)
        info = {"latency": latency, "reply": text[:60]}
        if not moves:
            info["error"] = f"no moves in reply {text[:40]!r}"
            moves = ["stay"]
        return [names.index(n) for n in moves], info


class RandomPlanner:
    """Control: waits `latency`, then returns plan_len random legal moves ("random") or stays ("still")."""

    def __init__(self, kind: str, plan_len: int, latency: float):
        self.kind, self.plan_len, self.latency = kind, plan_len, latency
        self.label = f"{kind} planner"
        self.latency_desc = f"{latency:g}s fixed, plans of {plan_len}"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def plan(self, game, k, role, rng):
        await asyncio.sleep(self.latency)
        here = game.states[k][0 if role == "pursuer" else 1]
        actions = []
        for _ in range(self.plan_len):
            a = 0 if self.kind == "still" else int(rng.choice(np.flatnonzero(game.legal[role][here])))
            actions.append(a)
            here = int(game.move[role][here, a])
        return actions, {"latency": self.latency}
