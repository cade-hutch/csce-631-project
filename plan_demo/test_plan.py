"""Offline checks: python test_plan.py (no API calls; the LLM planner talks to a fake server)."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx2 as httpx  # the HTTP library this OpenAI SDK version uses
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from plan_engine import run_planned  # noqa: E402
from planners import LLMPlanner, parse_plan  # noqa: E402

from maps_rt import LiteGame, pillar_map  # noqa: E402  (path set up by planners)
from rt_engine import Match  # noqa: E402

NAMES = ["stay", "up", "down", "left", "right"]


def test_parse_plan():
    assert parse_plan("up, up, left", NAMES, 5) == ["up", "up", "left"]
    assert parse_plan("Up,Down , RIGHT.", NAMES, 5) == ["up", "down", "right"]
    assert parse_plan("Move up then left, then stay", NAMES, 5) == ["up", "left", "stay"]
    assert parse_plan("up, up, up, up, up, up, up", NAMES, 5) == ["up"] * 5     # cut at plan_len
    assert parse_plan("up-left, left", NAMES, 5) == ["left"]                    # not an evader move
    assert parse_plan("north", NAMES, 5) == []


class StayingPursuer:
    label = "stays"

    async def decide(self, game, k, role, rng):
        await asyncio.sleep(0.05)
        return 0, {"latency": 0.05}


class ScriptedPlanner:
    """Always returns the same plan; records when each plan was requested and from which cell."""

    def __init__(self, names, latency):
        self.names, self.latency, self.calls = names, latency, []
        self.label = "scripted"

    async def plan(self, game, k, role, rng):
        self.calls.append((time.monotonic(), game.cells[game.states[k][1]]))
        await asyncio.sleep(self.latency)
        return [game.actions[role].index(n) for n in self.names], {"latency": self.latency}


def play(mode):
    game = LiteGame(pillar_map(9))
    m = Match(game, game.state_of((0, 0), (8, 8)), {"pursuer": "p", "evader": "e"}, 1.0)
    planner = ScriptedPlanner(["up", "up", "left", "left"], latency=0.2)
    asyncio.run(run_planned(game, m, StayingPursuer(), planner, 0.1, mode, 4, np.random.default_rng(0)))
    moves = [e["t"] for e in m.events if e["role"] == "evader"]
    calls = [(t - m.started, cell) for t, cell in planner.calls]
    return m, moves, calls


def test_think_then_act():
    m, moves, calls = play("think-then-act")
    assert calls[0][1] == (8, 8) and calls[1][1] == (6, 6), calls       # plan 2 starts where plan 1 ended
    assert calls[1][0] >= moves[3] - 0.01, (calls, moves)               # ...and only after plan 1 finished
    assert abs(moves[0] - 0.2) < 0.05 and abs(moves[3] - moves[0] - 0.3) < 0.05, moves  # one move per 0.1 s
    assert m.result == "time"


def test_pipeline():
    m, moves, calls = play("pipeline")
    assert calls[0][1] == (8, 8) and calls[1][1] == (6, 6), calls       # planned from where the queue ends
    assert calls[1][0] < moves[3] - 0.1, (calls, moves)                 # requested while plan 1 is still walking
    gaps = np.diff(moves[:8])
    assert gaps.max() < 0.15, gaps                                     # no standing still between plans


def test_llm_planner_against_fake_server():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "up, up, left"}}]})

    os.environ.setdefault("OPENAI_API_KEY", "test-key")
    game = LiteGame(pillar_map(9))
    k = game.state_of((0, 0), (8, 8))

    async def run():
        p = LLMPlanner("openai", "fake", 5, 0.1, "pipeline",
                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        async with p:
            return await p.plan(game, k, "evader", np.random.default_rng(0))

    actions, info = asyncio.run(run())
    assert [game.actions["evader"][a] for a in actions] == ["up", "up", "left"], info
    system = seen["body"]["messages"][0]["content"]
    assert "up to 5 moves" in system and "where your current sequence will leave you" in system


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
