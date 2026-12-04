"""Offline checks for the position quiz: python test_quiz.py (no API calls; the LLM talks to a fake server)."""

import asyncio
import json
import os
import tempfile
from pathlib import Path

import httpx2 as httpx  # the HTTP library this OpenAI SDK version uses
import numpy as np

from quiz import (ROLES, LLMExit, Prompt, Solved, ask, baseline_answers, load_or_pick, pick_positions, run, summary,
                  tags)
from solver_exits import requires_mixing

S = Solved("9x7_top")
G = S.game
QUIZ = pick_positions(S, 40, 0)


def test_counts_and_positions_meet_the_definition():
    assert QUIZ["qualifying"] == {"pursuer": 466, "evader": 1444}
    V = S.V
    Q = G.q_values(V)
    mix = requires_mixing(V, Q)
    for role in ROLES:
        ks = [p["k"] for p in QUIZ["positions"][role]]
        assert len(ks) == 40 == len(set(ks))
        for pos in QUIZ["positions"][role]:
            k = pos["k"]
            p, e = G.states[k]
            assert [list(G.cells[p]), list(G.cells[e])] == [pos["pursuer"], pos["evader"]]
            if role == "pursuer":
                legal = G.legal["pursuer"][p]
                safe = legal & (Q[k].min(1) >= V[k] - 0.02)
                assert V[k] >= 0.999 and not mix["pursuer"][k]
            else:
                legal = G.legal["evader"][e]
                safe = legal & (Q[k].max(0) <= V[k] + 0.02)
                assert V[k] < 0.999 and not mix["evader"][k]
            assert safe.any() and (legal & ~safe).any()
            assert abs(pos["share_safe"] - safe.sum() / legal.sum()) < 1e-12
            assert pos["pursuer_on_exit"] == (p in G.exits) and pos["distance"] == G.dist["pursuer"][p, e]
    assert pick_positions(S, 40, 0) == QUIZ and pick_positions(S, 40, 1) != QUIZ   # the seed fixes the set


def test_baselines():
    rows = baseline_answers(S, QUIZ, 0)
    for role in ROLES:
        mm = [rows["minimax", role, p["k"]] for p in QUIZ["positions"][role]]
        assert all(r["safe"] == 1 for r in mm) and all(abs(r["safe_mass"] - 1) < 1e-9 for r in mm)
        rnd = [rows["random", role, p["k"]]["safe_mass"] for p in QUIZ["positions"][role]]
        assert abs(np.mean(rnd) - np.mean([p["share_safe"] for p in QUIZ["positions"][role]])) < 1e-12


def test_hand_checked_position():
    """Pursuer on the left exit (0, 0), evader at (4, 4): only `right` keeps the hold. After `stay` the evader
    wins the race to the right exit (0, 8): it is 7 moves away, the pursuer 8."""
    k = G.state_of((0, 0), (4, 4))
    assert S.V[k] == 1.0 and not S.mix["pursuer"][k] and k in S.candidates("pursuer")
    t = tags(S, "pursuer", k)
    assert t["safe_moves"] == ["right"] and t["unsafe_moves"] == ["stay", "down"] and t["pursuer_on_exit"]
    p, e = G.states[k]
    x = G.cells.index((0, 8))
    assert G.dist["pursuer"][p, x] == 8 and G.dist["evader"][e, x] == 8
    up = G.move["evader"][e, G.actions["evader"].index("up")]
    assert G.dist["evader"][up, x] == 7


def test_llm_against_fake_server():
    reply, seen = {}, {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": "fake-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": reply["text"]}}]})

    os.environ.setdefault("OPENAI_API_KEY", "test-key")
    pos = tags(S, "pursuer", G.state_of((0, 0), (4, 4)))   # legal: stay, down, right; only right is safe

    async def answer(text):
        reply["text"] = text
        llm = LLMExit(Prompt("turns", "30 turns", hints=True, distances=True), "move", provider="openai",
                      model="fake-model", reasoning_effort="low",
                      http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        async with llm:
            return await ask(llm, S, "llm-low-hd", "pursuer", pos, 0)

    r = asyncio.run(answer("right"))
    assert (r["move"], r["safe"], r["safe_mass"], r["error"]) == ("right", 1, 1.0, None)
    assert r["model"] == "fake-model" and r["player"] == "fake-model (low)" and r["latency"] >= 0
    assert seen["body"]["reasoning_effort"] == "low"
    assert "Reply with only the name of one available move" in seen["body"]["messages"][0]["content"]
    assert "moves_to_each_exit" in seen["body"]["messages"][1]["content"]
    r = asyncio.run(answer("`stay`"))
    assert (r["move"], r["safe"], r["error"]) == ("stay", 0, None)
    for bad in ("up", "up-right", "I am not sure."):   # illegal here (wall above, pillar down-right) or garbled
        r = asyncio.run(answer(bad))
        assert r["move"] is None and r["safe"] == 0 and r["safe_mass"] == 0 and r["error"], bad


class Stub:
    """Stands in for Jev: uniform probabilities over the legal moves. Calls fail on `broken` positions."""

    label = "stub"

    def __init__(self, broken=()):
        self.calls, self.broken = 0, set(broken)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def decide(self, game, k, role, rng):
        self.calls += 1
        if k in self.broken:
            raise RuntimeError("server down")
        here = game.states[k][ROLES.index(role)]
        legal = np.flatnonzero(game.legal[role][here])
        probs = {game.actions[role][a]: 1 / len(legal) for a in legal}
        return int(rng.choice(legal)), {"latency": 0.01, "probs": probs, "model": "stub-1"}


def test_cache_and_resume():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        quiz = load_or_pick(S, 4, 0, out)
        assert load_or_pick(S, 4, 0, out) == quiz                 # loaded, not picked again
        try:
            load_or_pick(S, 5, 0, out)
            raise AssertionError("a different --n must not reuse the saved positions")
        except SystemExit:
            pass
        broken = quiz["positions"]["evader"][0]["k"]
        first = Stub(broken=[broken])
        asked, text = run({"stub": first}, S, quiz, out)
        assert asked == 8 and first.calls == 9                    # 8 questions, the broken one asked twice
        lines = (out / "answers.jsonl").read_text().splitlines()
        assert len(lines) == 8
        failed = [json.loads(line) for line in lines if json.loads(line)["failed"]]
        assert len(failed) == 1 and failed[0]["k"] == broken and failed[0]["safe"] == 0
        assert "server down" not in failed[0]["error"]            # type only, never the message
        for rec in map(json.loads, lines):
            assert {"condition", "role", "k", "pursuer", "evader", "move", "safe", "safe_mass", "probs", "latency",
                    "error", "model", "version", "when"} <= rec.keys()

        again = Stub(broken=[broken])
        asked2, text2 = run({"stub": again}, S, quiz, out)
        assert asked2 == 0 and again.calls == 0 and text2 == text
        assert (out / "summary.txt").read_text() == text + "\n"
        stub_rows = [line.split() for line in text.splitlines() if line.startswith("stub ")]
        assert [r[1] for r in stub_rows[:2]] == ["4", "4"]           # n per role in the main tables
        assert stub_rows[1][7] == "1"                               # the failed call is an error

        fixed = Stub()
        asked3, _ = run({"stub": fixed}, S, quiz, out, retry_failed=True)
        assert asked3 == 1 and fixed.calls == 1
        assert summary(S, quiz, {}, 0) != text                    # the stub rows come from the answers file

        class Other(Stub):
            label = "other"
        try:
            run({"stub": Other()}, S, quiz, out)
            raise AssertionError("answers from another player must not be mixed in")
        except SystemExit:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
