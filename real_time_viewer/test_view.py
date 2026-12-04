"""Offline checks: python test_view.py (no API calls; the LLM talks to a fake server)."""

import asyncio
import json
import os
from types import SimpleNamespace

import httpx2 as httpx  # the HTTP library this OpenAI SDK version uses
import numpy as np

from exit_engine import ExitMatch, Recorded, run_live, run_turns
from exit_players import LLMExit, Prompt, TableExit, make_player

from exit_game import escape_stats, outcome_probs, start_state  # noqa: E402  (phase4, path set up by exit_players)
from exit_maps import STARTS  # noqa: E402
from solutions import load_or_solve  # noqa: E402

GAME, V, X, Y, _ = load_or_solve("9x9_top")
START = start_state(GAME, STARTS["9x9_top"])


def test_prompt_mentions_exits():
    q = Prompt("turns", "40 turns")
    k = GAME.state_of((0, 4), (0, 1))   # evader one step right of the left exit (0, 0)
    state, rules, criteria = q.question(GAME, k, "evader")
    assert state["exits"] == ["(0, 0)", "(0, 8)"]
    assert state["map"][0] == "XE..P...X"
    assert criteria["left"] == "Move left to (0, 0), an exit."
    assert "'X' is an exit" in rules and "swap cells" in rules and "after 40 turns" in rules
    real = Prompt("real", "30 seconds").rules(GAME, "pursuer")
    assert "There are no turns" in real and "swap" not in real and "8 directions" in real


def test_memory_and_hints():
    A = GAME.actions
    q = Prompt("turns", "40 turns", memory=5, hints=True)
    m = ExitMatch(GAME, GAME.state_of((0, 7), (4, 8)), {"pursuer": "p", "evader": "e"}, 30, "turns")
    q.match = m
    for pm, em in [("right", "up"), ("stay", "up")]:   # pursuer onto the right exit, evader up the right column
        m.apply({"pursuer": (A["pursuer"].index(pm), 0, 0), "evader": (A["evader"].index(em), 0, 0)}, 1.0)
    state, rules, criteria = q.question(GAME, m.k(), "evader")
    assert state["exits"] == ["(0, 0)", "(0, 8), the pursuer is standing on it"]
    assert state["your_last_moves"] == ["up to (3, 8)", "up to (2, 8)"]
    assert state["opponent_last_moves"] == ["right to (0, 8)", "stay at (0, 8)"]
    assert criteria["up"] == "Move up to (1, 8), next to the pursuer."
    assert criteria["left"] == "Move left to (2, 7)."
    assert "last 5 turns" in rules and "'next to' a player" in rules
    state, _, criteria = q.question(GAME, m.k(), "pursuer")
    assert state["exits"][1] == "(0, 8), you are standing on it"
    assert criteria["down"] == "Move down to (1, 8), next to the evader."
    assert criteria["left"] == "Move left to (0, 7)."
    _, _, criteria = q.question(GAME, GAME.state_of((0, 8), (1, 8)), "evader")
    assert criteria["up"] == "Move up to (0, 8), an exit, where the pursuer is."
    for _ in range(6):
        m.apply({"pursuer": (0, 0, 0), "evader": (0, 0, 0)}, 2.0)
    assert len(q.question(GAME, m.k(), "evader")[0]["your_last_moves"]) == 5
    real = Prompt("real", "30 seconds", memory=3)
    real.match = m
    state, rules, criteria = real.question(GAME, m.k(), "evader")
    assert len(state["opponent_last_moves"]) == 3 and state["opponent_last_moves"][0].endswith(" s ago")
    assert "how long ago" in rules and "next to" not in rules and "standing on" not in str(state["exits"])
    dist = Prompt("turns", "40 turns", distances=True)
    k = GAME.state_of((0, 8), (2, 8))          # pursuer on the right exit, evader two below it
    state, rules, _ = dist.question(GAME, k, "evader")
    assert state["moves_to_each_exit"] == {"(0, 0)": {"you": 10, "opponent": 8}, "(0, 8)": {"you": 2, "opponent": 0}}
    assert "`moves_to_each_exit`" in rules and "on the same turn, the evader is caught there." in rules
    assert "same turn" not in Prompt("real", "30 seconds", distances=True).rules(GAME, "evader")
    state, _, _ = dist.question(GAME, k, "pursuer")
    assert state["moves_to_each_exit"]["(0, 0)"] == {"you": 8, "opponent": 10}
    plain = Prompt("real", "30 seconds")       # defaults: nothing new in the prompt
    state, rules, _ = plain.question(GAME, m.k(), "evader")
    assert "your_last_moves" not in state and "moves_to_each_exit" not in state
    assert "last_moves" not in rules and "moves_to_each_exit" not in rules
    assert rules.count("The pursuer wants to stop it.") == 1 and "guarding" not in rules


def test_escape_and_capture_rules():
    A = GAME.actions
    k = GAME.state_of((1, 0), (0, 1))   # evader right of the left exit (0, 0), pursuer just below the exit
    m = ExitMatch(GAME, k, {"pursuer": "p", "evader": "e"}, 30, "turns")
    m.apply({"pursuer": (A["pursuer"].index("up"), 0, 0), "evader": (A["evader"].index("left"), 0, 0)}, 1.0)
    assert m.result == "caught"         # both on the exit: capture beats escape
    m = ExitMatch(GAME, k, {"pursuer": "p", "evader": "e"}, 30, "turns")
    m.apply({"pursuer": (A["pursuer"].index("stay"), 0, 0), "evader": (A["evader"].index("left"), 0, 0)}, 1.0)
    assert m.result == "escaped"


def test_turns_match_the_solver():
    """minimax vs minimax in lock-step turns escapes as often as the solver says, from the position
    whose outcome is most uncertain (from the fixed start a correct pursuer always holds)."""
    k0 = int(np.argmin(np.abs(outcome_probs(GAME, X, Y, 40)[0] - 0.5)))
    exact = escape_stats(GAME, X, Y, k0, 40)[0]
    assert 0.2 < exact < 0.8, exact
    rng = np.random.default_rng(0)
    players = {"pursuer": TableExit("minimax", X, 0.0), "evader": TableExit("minimax", Y, 0.0)}

    async def many(n):
        out = []
        for _ in range(n):
            m = ExitMatch(GAME, k0, {r: "minimax" for r in players}, 30, "turns")
            await run_turns(GAME, m, {r: Recorded(p, m) for r, p in players.items()}, rng, 40, 0.0)
            out.append(m)
        return out

    games = asyncio.run(many(400))
    rate = np.mean([m.result == "escaped" for m in games])
    assert abs(rate - exact) < 0.07, (rate, exact)
    log = games[0].log
    assert {e["role"] for e in log} == {"pursuer", "evader"} and all(e["played"] for e in log)
    p, e = GAME.states[k0]
    assert log[0]["turn"] == 1 and log[0]["pursuer"] == GAME.cells[p] and log[0]["evader"] == GAME.cells[e]


def test_real_time_game_runs_and_logs():
    args = SimpleNamespace(bot_latency=0.01)
    players = {"pursuer": make_player("greedy", "pursuer", GAME, X, Y, None, args),
               "evader": make_player("still", "evader", GAME, X, Y, None, args)}
    m = ExitMatch(GAME, START, {r: p.label for r, p in players.items()}, 3.0, "real")
    asyncio.run(run_live(GAME, m, {r: Recorded(p, m) for r, p in players.items()}, np.random.default_rng(0)))
    assert m.result in ("caught", "time")     # a still evader can never escape
    assert m.log and "turn" not in m.log[0]


def test_llm_probs_against_fake_server():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        content = json.dumps({"stay": 0.0, "up": 0.0, "down": 0.0, "left": 1.0, "right": 0.0})
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]})

    os.environ.setdefault("OPENAI_API_KEY", "test-key")
    k = GAME.state_of((0, 4), (0, 1))

    async def run():
        llm = LLMExit(Prompt("turns", "40 turns"), "probs", provider="openai", model="fake-model",
                      reasoning_effort="none", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        async with llm:
            return await llm.decide(GAME, k, "evader", np.random.default_rng(0))

    a, info = asyncio.run(run())
    assert GAME.actions["evader"][a] == "left" and info["probs"]["left"] == 1.0
    body = seen["body"]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert set(body["response_format"]["json_schema"]["schema"]["required"]) == {"stay", "left", "right"}  # wall above, pillar below
    assert body["reasoning_effort"] == "none"
    assert "'X' is an exit" in body["messages"][0]["content"]
    assert "left: Move left to (0, 0), an exit." in body["messages"][1]["content"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
