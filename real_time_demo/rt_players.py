"""Players for the real-time game.

Every player has `async decide(game, k, role, rng) -> (action index, info)`, where k is the state it
saw when it started deciding and info["latency"] is how long the decision took.

- TablePlayer: a fixed policy table (minimax, greedy, random, or the study's saved Jev/LLM answers)
  plus a latency model. It also has `decide_sim` for the offline simulator, which needs no waiting.
- JevLive: TypeSafe Jev, called live. It samples a move from Jev's probabilities.
- ChatLLMLive: any OpenAI-compatible chat API (OpenAI, Groq, Cerebras, Gemini, ...), asked to reply
  with one move name, the fastest way to get a move out of an LLM.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "phase2"), str(ROOT / "phase3")]
from agents import JevPlayer, LLMPlayer, build_question, cache_key, cache_path, load_cache, policy_from_cache  # noqa: E402
from game import Game, greedy_policy, random_policy  # noqa: E402

load_dotenv(ROOT / "phase2" / ".env")  # TYPESAFE_API_KEY, OPENAI_API_KEY
load_dotenv(HERE / ".env")             # GROQ_API_KEY, CEREBRAS_API_KEY, GEMINI_API_KEY, ...

STUDY_RESULTS = ROOT / "phase3" / "results"

RT_RULES = """\
You are the {role} in a two-player pursuit-evasion game on a grid, played in real time.

- Cells are (row, col), zero-indexed: (0, 0) is the top-left cell, row grows downward, col grows rightward.
- In `map`, '#' is a wall, '.' is open, 'P' is the pursuer and 'E' is the evader.
- There are no turns. Each player moves one cell as soon as it decides, then decides again, so the faster
  you decide, the more often you move. Your opponent may move while you are deciding.
- The pursuer can stay or move one cell in any of 8 directions (including diagonals).
  The evader can stay or move one cell up, down, left, or right.
  Nobody can move into a wall or off the grid.
- The evader is caught as soon as both players are on the same cell.
- The pursuer wants to catch the evader as soon as possible.
  The evader wants to avoid capture for as long as possible.

Which move should you make now?"""

LLM_REPLY = "\n\nReply with only the name of one available move, nothing else."

# name -> (base_url, env var with the key). All speak the OpenAI chat-completions API.
PROVIDERS = {
    "openai": (None, "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
}

TABLE_PLAYERS = ["minimax", "greedy", "random", "jev-cached", "llm-cached", "jev-cached-argmax", "llm-cached-argmax"]
LIVE_PLAYERS = ["jev", "llm"]
CONTROL_PLAYERS = ["still", "wander"]  # no model, no tables: work on any map, including LiteGame


class ControlPlayer:
    """A baseline with no intelligence, for any map: 'still' never moves, 'wander' picks a random legal
    move. It waits a fixed latency per decision, so it can stand in for a model at that model's speed."""

    def __init__(self, kind: str, latency: float):
        self.kind, self.latency = kind, latency
        self.label = kind
        self.latency_desc = f"{latency:g}s fixed"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def decide(self, game, k, role, rng):
        await asyncio.sleep(self.latency)
        if self.kind == "still":
            return 0, {"latency": self.latency}
        here = game.states[k][0 if role == "pursuer" else 1]
        return int(rng.choice(np.flatnonzero(game.legal[role][here]))), {"latency": self.latency}


# ----------------------------------------------------------------------------- latency models


def fixed_latency(seconds: float):
    return lambda rng: seconds


def recorded_latency(samples):
    arr = np.asarray(samples, dtype=float)
    return lambda rng: float(rng.choice(arr))


# ----------------------------------------------------------------------------- table players


class TablePlayer:
    """A policy table plus a latency model. Used live (it sleeps for the latency) and in the simulator."""

    def __init__(self, label: str, policy: np.ndarray, latency, latency_desc: str):
        self.label, self.policy, self.latency, self.latency_desc = label, policy, latency, latency_desc

    def decide_sim(self, k: int, rng) -> tuple[int, float]:
        return int(rng.choice(self.policy.shape[1], p=self.policy[k])), float(self.latency(rng))

    async def decide(self, game, k, role, rng):
        a, lat = self.decide_sim(k, rng)
        await asyncio.sleep(lat)
        return a, {"latency": lat}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass


def make_table_player(spec: str, game: Game, map_name: str, role: str, X, Y,
                      local_latency: float, latency_override: float | None) -> TablePlayer:
    """minimax/greedy/random decide instantly, so they get a fixed think time (local_latency).
    jev-cached/llm-cached replay the study's saved answers with latencies drawn from the ones recorded
    in the study (measured with 8-24 requests in flight). latency_override replaces either with a constant."""
    if spec in ("minimax", "greedy", "random"):
        policy = {"minimax": X if role == "pursuer" else Y, "greedy": None, "random": None}[spec]
        if spec == "greedy":
            policy = greedy_policy(game, role)
        elif spec == "random":
            policy = random_policy(game, role)
        lat = latency_override if latency_override is not None else local_latency
        return TablePlayer(spec, policy, fixed_latency(lat), f"{lat:g}s fixed")

    base = "jev" if spec.startswith("jev") else "llm"
    player = JevPlayer() if base == "jev" else LLMPlayer()
    cache = load_cache(cache_path(STUDY_RESULTS, player, map_name))
    missing = sum(cache_key(game, k, role) not in cache for k in range(len(game.states)))
    if missing:
        sys.exit(f"{spec}: {missing} saved {role} answers missing on {map_name}")
    policy = policy_from_cache(game, cache, role, argmax=spec.endswith("-argmax"))
    if latency_override is not None:
        return TablePlayer(spec, policy, fixed_latency(latency_override), f"{latency_override:g}s fixed")
    lats = [r["latency_s"] for r in cache.values()]
    return TablePlayer(spec, policy, recorded_latency(lats), f"recorded, median {np.median(lats):.2f}s")


# ----------------------------------------------------------------------------- live players


class JevLive:
    """TypeSafe Jev with the real-time prompt; samples its move from Jev's probabilities."""

    def __init__(self, argmax: bool = False):
        self.argmax = argmax
        self.label = "jev (live)" + (" argmax" if argmax else "")
        self.latency_desc = "live API"

    async def __aenter__(self):
        from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

        self.client = AsyncTypeSafeClient(retry=RetryPolicy(max_retries=2))
        return self

    async def __aexit__(self, *exc):
        await self.client.aclose()

    async def decide(self, game, k, role, rng):
        from typesafe_sdk import Choice

        state, _, criteria = build_question(game, k, role)
        t0 = time.monotonic()
        resp = await self.client.system_one(
            state=state, questions={"move": Choice(instructions=RT_RULES.format(role=role), criteria=criteria)})
        latency = time.monotonic() - t0
        probs = resp.choices["move"].probabilities
        names = list(probs)
        p = np.clip([probs[n] for n in names], 0, None)
        p = p / p.sum() if p.sum() > 0 else np.full(len(names), 1 / len(names))
        name = names[int(np.argmax(p))] if self.argmax else names[int(rng.choice(len(names), p=p))]
        return game.actions[role].index(name), {"latency": latency, "model": resp.model}


def parse_move(text: str, options: list[str]) -> str | None:
    """The move named in a reply. Whole-word matching, so 'up' doesn't match inside 'up-left'."""
    t = text.strip().lower().strip("`'\".*:!> \n")
    if t in options:
        return t
    hits = [(m.start(), o) for o in options
            for m in re.finditer(rf"(?<![a-z-]){re.escape(o)}(?![a-z-])", t)]
    return min(hits)[1] if hits else None


class ChatLLMLive:
    """An OpenAI-compatible chat model, asked to reply with one move name.
    An unparseable reply counts as 'stay' and is recorded as an error."""

    def __init__(self, provider: str, model: str, base_url: str | None = None, max_tokens: int | None = None,
                 reasoning_effort: str | None = None, http_client=None):
        default_url, self.key_env = PROVIDERS[provider]
        self.base_url = base_url or default_url
        self.model, self.max_tokens, self.reasoning_effort = model, max_tokens, reasoning_effort
        self.http_client = http_client  # for tests
        self.label = f"{model} ({provider})"
        self.latency_desc = "live API"

    async def __aenter__(self):
        from openai import AsyncOpenAI

        key = os.environ.get(self.key_env)
        if not key:
            raise SystemExit(f"no {self.key_env}: add it to real_time_demo/.env (see .env.example)")
        self.client = AsyncOpenAI(api_key=key, base_url=self.base_url, timeout=30, max_retries=1,
                                  http_client=self.http_client)
        return self

    async def __aexit__(self, *exc):
        await self.client.close()

    def request(self, game, k, role) -> tuple[dict, list[str]]:
        state, _, criteria = build_question(game, k, role)
        moves = "\n".join(f"- {name}: {desc}" for name, desc in criteria.items())
        kwargs = {"model": self.model, "messages": [
            {"role": "system", "content": RT_RULES.format(role=role) + LLM_REPLY},
            {"role": "user", "content": f"State:\n{json.dumps(state, indent=2)}\n\nAvailable moves:\n{moves}"}]}
        if self.max_tokens:
            kwargs["max_completion_tokens"] = self.max_tokens
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs, list(criteria)

    async def decide(self, game, k, role, rng):
        kwargs, options = self.request(game, k, role)
        t0 = time.monotonic()
        resp = await self.client.chat.completions.create(**kwargs)
        latency = time.monotonic() - t0
        text = resp.choices[0].message.content or ""
        name = parse_move(text, options)
        info = {"latency": latency, "model": resp.model, "reply": text[:40]}
        if name is None:
            info["error"] = f"unparseable reply {text[:40]!r}"
            name = "stay"
        return game.actions[role].index(name), info
