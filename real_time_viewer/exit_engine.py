"""The exit game in real time (the real-time demo's engine plus escapes) and in lock-step turns.

Real time: each player moves the moment its decision finishes, then decides again (rt_engine.run_live).
Turns: each turn both players decide from the same position and their moves are applied together, with
the turn-based rules (same cell or swap = caught): the game the phase 4 solver solves.
In both, capture is checked before escape, and a game with no capture or escape by the limit is "held"
(the pursuer kept the evader in).
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "real_time_demo"))
from rt_engine import ROLES, Match, run_live  # noqa: F401  (run_live is re-exported for view.py)


class ExitMatch(Match):
    """Match.result: None, "caught", "escaped" or "time" (held)."""

    def __init__(self, game, start_k, labels, time_limit, clock: str = "real"):
        super().__init__(game, start_k, labels, time_limit)
        self.clock, self.turn = clock, 0
        self.log = []      # one entry per decision, see Recorded
        self.history = {r: [] for r in ROLES}   # played moves per side, for the prompt's memory
        self.started = time.monotonic()

    def apply(self, moves: dict, t: float):
        super().apply(moves, t)
        for role, (a, *_) in moves.items():
            self.history[role].append({"t": t, "move": self.game.actions[role][a],
                                       "to": self.game.cells[self.side[role].pos]})
        if self.result is None and self.side["evader"].pos in self.game.exits:
            self.result, self.t_end = "escaped", t


class Recorded:
    """Wraps a player and logs every decision: when it finished, the position it was made from, the
    move, latency, probabilities (if any), and whether it was played (a real-time decision that
    finishes after the game ended is dropped)."""

    def __init__(self, player, m: ExitMatch):
        self.player, self.m = player, m
        self.label, self.latency_desc = player.label, player.latency_desc

    async def decide(self, game, k, role, rng):
        a, info = await self.player.decide(game, k, role, rng)
        p, e = game.states[k]
        entry = {"t": round(time.monotonic() - self.m.started, 3), "role": role,
                 "pursuer": game.cells[p], "evader": game.cells[e], "move": game.actions[role][a],
                 "played": self.m.result is None, **info}
        if self.m.clock == "turns":
            entry["turn"] = self.m.turn + 1
        entry["latency"] = round(entry["latency"], 3)
        self.m.log.append(entry)
        return a, info


async def run_turns(game, m: ExitMatch, players: dict, rng, turn_limit: int, turn_delay: float):
    """Lock-step turns. turn_delay = minimum seconds per turn, so a person can follow the game."""
    m.started = time.monotonic()

    def now():
        return time.monotonic() - m.started

    async def ask(role, k):
        s, t0 = m.side[role], now()
        try:
            a, info = await players[role].decide(game, k, role, rng)
        except Exception as ex:  # noqa: BLE001 - an API error makes this player stay for the turn
            a, info = 0, {"latency": now() - t0, "error": f"{type(ex).__name__}: {str(ex)[:60]}"}
        if info.get("error"):
            s.errors += 1
            s.last_error = info["error"]
        return a, info

    while m.turn < turn_limit:
        t_turn = now()
        k = m.k()
        for role in ROLES:
            m.side[role].thinking_since = t_turn
        answers = await asyncio.gather(*(ask(r, k) for r in ROLES))
        m.apply({r: (a, info["latency"], 0) for r, (a, info) in zip(ROLES, answers)}, now())
        m.turn += 1
        if m.result:
            return
        await asyncio.sleep(max(0.0, turn_delay - (now() - t_turn)))
    m.result, m.t_end = "time", now()
