"""Offline checks: python test_rt.py (no API calls; the LLM backend talks to a fake server)."""

import asyncio
import json
import os

import httpx2 as httpx  # the HTTP library this OpenAI SDK version uses
import numpy as np

from rt_engine import simulate
from rt_players import ChatLLMLive, TablePlayer, fixed_latency, parse_move

from game import Game, MAPS  # noqa: E402  (path set up by rt_players)
from solver import capture_stats, shapley  # noqa: E402


def test_parse_move():
    opts = ["stay", "up", "down", "left", "right", "up-left", "down-right"]
    assert parse_move("up-left", opts) == "up-left"
    assert parse_move("  `Up` ", opts) == "up"
    assert parse_move("I'll go up-left.", opts) == "up-left"      # 'up' inside 'up-left' doesn't count
    assert parse_move("Move: down-right", opts) == "down-right"
    assert parse_move("left, then maybe up", opts) == "left"       # first move named wins
    assert parse_move("north", opts) is None


def test_chat_llm_against_fake_server():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "down-left"}}]})

    os.environ.setdefault("GROQ_API_KEY", "test-key")
    game = Game(MAPS["5x5_pillars"])
    k = game.state_of((3, 4), (4, 4))

    async def run():
        llm = ChatLLMLive("groq", "fake-model", max_tokens=5,
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        async with llm:
            return await llm.decide(game, k, "pursuer", np.random.default_rng(0))

    a, info = asyncio.run(run())
    assert game.actions["pursuer"][a] == "down-left", info
    assert seen["url"].startswith("https://api.groq.com/openai/v1/chat/completions")
    assert seen["body"]["max_completion_tokens"] == 5
    assert "real time" in seen["body"]["messages"][0]["content"]
    assert "down-left: Move down-left to (4, 3)." in seen["body"]["messages"][1]["content"]


def test_equal_latency_matches_turn_based_game():
    """Equal fixed latencies make the real-time game the turn-based one, so capture rate must match."""
    game = Game(MAPS["5x5_pillars"])
    _, X, Y, _ = shapley(game)
    start = game.state_of((0, 0), (4, 4))
    exact, _ = capture_stats(game, X, Y, start, 30)
    players = {"pursuer": TablePlayer("minimax", X, fixed_latency(1.0), ""),
               "evader": TablePlayer("minimax", Y, fixed_latency(1.0), "")}
    rng = np.random.default_rng(0)
    n = 2000
    caught = sum(simulate(game, start, players, 30.0, rng).result == "caught" for _ in range(n))
    assert abs(caught / n - exact) < 0.015, (caught / n, exact)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
