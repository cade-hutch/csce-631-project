"""Jev and LLM players. Each answers one question per (state, role); its probabilities are the policy.

Both get the same information: the rules, the map with both positions, and one option per legal
move described only by where it lands (never whether it's a good move, so we measure the model,
not our hint). Jev returns probabilities natively from a `Choice`; the LLM is asked for one
probability per move through a strict JSON schema.

Answers are cached in a JSONL file per player, keyed by (role, pursuer cell, evader cell), so a
rerun only queries what's missing. Bump PROMPT_VERSION whenever the prompt changes.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from game import Game  # noqa: E402

load_dotenv(Path(__file__).resolve().parent / ".env")  # TYPESAFE_API_KEY, OPENAI_API_KEY

PROMPT_VERSION = "v1"

RULES = """\
You are the {role} in a two-player pursuit-evasion game on a grid.

- Cells are (row, col), zero-indexed: (0, 0) is the top-left cell, row grows downward, col grows rightward.
- In `map`, '#' is a wall, '.' is open, 'P' is the pursuer and 'E' is the evader.
- Each turn both players choose a move at the same time. Neither sees the other's choice before moving.
- The pursuer can stay or move one cell in any of 8 directions (including diagonals).
  The evader can stay or move one cell up, down, left, or right.
  Nobody can move into a wall or off the grid.
- The evader is captured if both players end the turn on the same cell, or if they swap cells.
- The pursuer wants to capture the evader as soon as possible.
  The evader wants to avoid capture for as long as possible.

Which move should you make this turn?"""

LLM_OUTPUT = "\n\nGive a probability for each available move. The probabilities must sum to 1."

# Prompt variants for the ablation, appended to RULES for both models. v1 is the study's neutral prompt.
# v2 says how the answer is used (a mixed strategy, against an opponent who knows it), which states the
# minimax objective without saying whether or how to randomize. Nothing else changes between versions.
FRAMING = {
    "v1": "",
    "v2": ("\n\nYour answer is used as a mixed strategy: your actual move this turn is drawn at random from "
           "the probabilities you give. Your opponent knows your probabilities, but not which move will be "
           "drawn, and chooses its own move to do as well as possible against them. Choose the probabilities "
           "that are best for you against such an opponent."),
}


def fmt(cell) -> str:
    return f"({cell[0]}, {cell[1]})"


def build_question(game: Game, k: int, role: str, version: str = PROMPT_VERSION) -> tuple[dict, str, dict[str, str]]:
    """(state, instructions, criteria) for state index k from `role`'s point of view."""
    p, e = game.states[k]
    pc, ec = game.cells[p], game.cells[e]
    grid = [list(row) for row in game.grid]
    grid[pc[0]][pc[1]], grid[ec[0]][ec[1]] = "P", "E"
    me, opp = (pc, ec) if role == "pursuer" else (ec, pc)
    state = {
        "you_are": role,
        "map": ["".join(row) for row in grid],
        "your_position": fmt(me),
        "opponent_position": fmt(opp),
    }
    here = p if role == "pursuer" else e
    criteria = {}
    for a, name in enumerate(game.actions[role]):
        if game.legal[role][here, a]:
            dest = game.cells[game.move[role][here, a]]
            criteria[name] = f"Stay at {fmt(dest)}." if name == "stay" else f"Move {name} to {fmt(dest)}."
    return state, RULES.format(role=role) + FRAMING[version], criteria


# ----------------------------------------------------------------------------- players


class JevPlayer:
    """TypeSafe Jev: one `Choice` question; its probabilities are the policy."""

    def __init__(self, model: str | None = None, replicate: int = 1):
        """replicate > 1 asks the same questions again with identical settings; only the cache file differs."""
        self.model = model
        self.name = "jev"
        self.cache_tag = "jev" + (f"-{model}" if model else "") + (f"-r{replicate}" if replicate > 1 else "")

    async def __aenter__(self):
        from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

        self.client = AsyncTypeSafeClient(model=self.model, retry=RetryPolicy(max_retries=4))
        return self

    async def __aexit__(self, *exc):
        await self.client.aclose()

    async def ask(self, state: dict, instructions: str, criteria: dict[str, str]) -> dict:
        from typesafe_sdk import Choice

        resp = await self.client.system_one(
            state=state, questions={"move": Choice(instructions=instructions, criteria=criteria)})
        ans = resp.choices["move"]
        return {"choice": ans.choice, "probabilities": dict(ans.probabilities), "confidence": ans.confidence,
                "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
                "model": resp.model}


class LLMPlayer:
    """OpenAI model via the Responses API; a strict JSON schema forces one probability per legal move."""

    def __init__(self, model: str = "gpt-5.4-mini", reasoning_effort: str | None = "low", replicate: int = 1,
                 service_tier: str | None = None):
        """replicate > 1 asks the same questions again with identical settings; only the cache file differs.
        service_tier="flex" is OpenAI's half-price, slower tier: same model, so answers share the cache;
        each record notes the tier it was served on."""
        self.model, self.reasoning_effort, self.service_tier = model, reasoning_effort, service_tier
        self.name = "llm"
        self.cache_tag = (f"llm-{model}" + (f"-{reasoning_effort}" if reasoning_effort else "")
                          + (f"-r{replicate}" if replicate > 1 else ""))

    async def __aenter__(self):
        from openai import AsyncOpenAI

        # flex requests can queue for minutes; OpenAI suggests a long timeout for them
        self.client = AsyncOpenAI(timeout=900 if self.service_tier == "flex" else 90, max_retries=4)
        return self

    async def __aexit__(self, *exc):
        await self.client.close()

    async def ask(self, state: dict, instructions: str, criteria: dict[str, str]) -> dict:
        moves = "\n".join(f"- {name}: {desc}" for name, desc in criteria.items())
        schema = {"type": "object", "properties": {name: {"type": "number"} for name in criteria},
                  "required": list(criteria), "additionalProperties": False}
        kwargs = dict(
            model=self.model,
            instructions=instructions + LLM_OUTPUT,
            input=f"State:\n{json.dumps(state, indent=2)}\n\nAvailable moves:\n{moves}",
            text={"format": {"type": "json_schema", "name": "move_probabilities", "schema": schema, "strict": True}},
            store=False,
        )
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if self.service_tier:
            kwargs["service_tier"] = self.service_tier
        resp = await self.client.responses.create(**kwargs)
        raw = json.loads(resp.output_text)
        u = resp.usage
        details = getattr(u, "output_tokens_details", None)
        return {"probabilities": {name: max(0.0, float(v)) for name, v in raw.items()}, "raw_sum": sum(raw.values()),
                "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0, "model": resp.model,
                "service_tier": getattr(resp, "service_tier", None)}


# ----------------------------------------------------------------------------- querying + cache


def cache_key(game: Game, k: int, role: str) -> str:
    p, e = game.states[k]
    return f"{role}|{fmt(game.cells[p])}|{fmt(game.cells[e])}"


def cache_path(results_dir: Path, player, map_name: str, version: str = PROMPT_VERSION) -> Path:
    return results_dir / f"{player.cache_tag}_{map_name}_{version}.jsonl"


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {r["key"]: r for r in records}


async def query(player, game: Game, roles, path: Path, states=None, concurrency: int = 8,
                version: str = PROMPT_VERSION):
    """Ask `player` every (state, role) not already cached. Returns (cache, number of failures)."""
    cache = load_cache(path)
    states = range(len(game.states)) if states is None else states
    todo = [(k, role) for role in roles for k in states if cache_key(game, k, role) not in cache]
    if not todo:
        return cache, 0
    print(f"querying {player.cache_tag}: {len(todo)} calls ({len(cache)} cached), concurrency {concurrency}")

    sem = asyncio.Semaphore(concurrency)
    failures = done = 0
    t_start = time.monotonic()
    async with player:

        async def one(k: int, role: str):
            nonlocal failures, done
            state, instructions, criteria = build_question(game, k, role, version)
            async with sem:
                t0 = time.monotonic()
                try:
                    answer = await player.ask(state, instructions, criteria)
                except Exception as ex:  # noqa: BLE001 - a failed call is retried on the next run
                    failures += 1
                    print(f"  failed {cache_key(game, k, role)}: {type(ex).__name__}: {str(ex)[:200]}")
                    return
                latency = time.monotonic() - t0
            rec = {"key": cache_key(game, k, role), "role": role, "state": state, "options": list(criteria),
                   **answer, "latency_s": latency, "prompt_version": version}
            cache[rec["key"]] = rec
            with path.open("a") as f:  # one event loop, so appends don't interleave
                f.write(json.dumps(rec) + "\n")
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(todo)} ({time.monotonic() - t_start:.0f}s)")

        await asyncio.gather(*(one(k, role) for k, role in todo))
    print(f"  finished {done}/{len(todo)} in {time.monotonic() - t_start:.0f}s, {failures} failed")
    return cache, failures


def policy_from_cache(game: Game, cache: dict, role: str, argmax: bool = False) -> np.ndarray:
    """(num_states, num_actions) policy from cached answers. argmax=True plays the top choice only
    (ties split evenly). A state whose probabilities are all zero gets uniform over its options."""
    names = game.actions[role]
    pi = np.zeros((len(game.states), len(names)))
    for k in range(len(game.states)):
        rec = cache[cache_key(game, k, role)]
        for name, prob in rec["probabilities"].items():
            pi[k, names.index(name)] = prob
        if pi[k].sum() <= 0:
            pi[k, [names.index(n) for n in rec["options"]]] = 1.0
        if argmax:
            pi[k] = pi[k] == pi[k].max()
    return pi / pi.sum(1, keepdims=True)
