"""Real-time rules, a live (wall-clock) runner and an offline event simulator.

Each player decides from the position it sees when it *starts* deciding, and its move happens the
moment the decision finishes, from wherever it is then (its own position can't change while it
thinks; the opponent's can). Then it starts deciding again. Capture = both on the same cell.

If two moves land at exactly the same instant (only possible in the simulator with fixed latencies),
they're applied together with the turn-based rules (same cell or swap). So with equal fixed latencies
the simulator reduces exactly to the turn-based game the study solves, which makes a good check.
"""

import asyncio
import time
from dataclasses import dataclass, field

ROLES = ("pursuer", "evader")
OTHER = {"pursuer": "evader", "evader": "pursuer"}


@dataclass
class Side:
    label: str
    pos: int
    decisions: int = 0
    thinking_since: float = 0.0
    latencies: list = field(default_factory=list)
    stale: list = field(default_factory=list)  # opponent moves that happened while this side was deciding
    last_move: str = ""
    errors: int = 0
    last_error: str = ""
    trail: list = field(default_factory=list)


class Match:
    def __init__(self, game, start_k: int, labels: dict, time_limit: float):
        p, e = game.states[start_k]
        self.game, self.time_limit, self.start_k = game, time_limit, start_k
        self.side = {"pursuer": Side(labels["pursuer"], p), "evader": Side(labels["evader"], e)}
        self.result = None   # None, "caught" or "time"
        self.t_end = None
        self.events = []

    def k(self) -> int:
        return self.game.index[(self.side["pursuer"].pos, self.side["evader"].pos)]

    def apply(self, moves: dict, t: float):
        """moves: role -> (action, latency, stale). One move, or two landing at the same instant."""
        old = {r: self.side[r].pos for r in ROLES}
        for role, (a, latency, stale) in moves.items():
            s = self.side[role]
            dest = int(self.game.move[role][s.pos, a])
            if dest != s.pos:
                s.trail = ([self.game.cells[s.pos]] + s.trail)[:4]
            s.pos = dest
            s.decisions += 1
            s.latencies.append(latency)
            s.stale.append(stale)
            s.last_move = self.game.actions[role][a]
            self.events.append({"t": t, "role": role, "action": int(a), "latency": latency, "stale": stale})
        P, E = self.side["pursuer"].pos, self.side["evader"].pos
        swapped = len(moves) == 2 and P == old["evader"] and E == old["pursuer"]
        if P == E or swapped:
            self.result, self.t_end = "caught", t


def simulate(game, start_k: int, players: dict, time_limit: float, rng) -> Match:
    """Offline event simulation with TablePlayers (no waiting)."""
    m = Match(game, start_k, {r: players[r].label for r in ROLES}, time_limit)
    pending = {}  # role -> (finish time, action, latency, opponent decisions seen at start)

    def start(role, t):
        a, latency = players[role].decide_sim(m.k(), rng)
        pending[role] = (t + latency, a, latency, m.side[OTHER[role]].decisions)
        m.side[role].thinking_since = t

    for role in ROLES:
        start(role, 0.0)
    while True:
        t = min(v[0] for v in pending.values())
        if t > time_limit + 1e-9:
            m.result, m.t_end = "time", time_limit
            return m
        due = {r: v for r, v in pending.items() if v[0] <= t + 1e-9}
        m.apply({r: (v[1], v[2], m.side[OTHER[r]].decisions - v[3]) for r, v in due.items()}, t)
        if m.result:
            return m
        for role in due:
            start(role, t)


async def run_live(game, m: Match, players: dict, rng):
    """Wall-clock game: each side loops decide -> move as fast as its backend answers.
    Sets m.started (time.monotonic() at the start) so a display can show the clock."""
    t0 = m.started = time.monotonic()
    done = asyncio.Event()

    def now():
        return time.monotonic() - t0

    async def loop(role):
        s, opp = m.side[role], m.side[OTHER[role]]
        while m.result is None:
            k, seen = m.k(), opp.decisions
            s.thinking_since = now()
            try:
                a, info = await players[role].decide(game, k, role, rng)
            except Exception as ex:  # noqa: BLE001 - an API error costs time, then it tries again
                s.errors += 1
                s.last_error = f"{type(ex).__name__}: {str(ex)[:60]}"
                await asyncio.sleep(0.5)
                continue
            if m.result is not None:
                return
            if info.get("error"):
                s.errors += 1
                s.last_error = info["error"]
            m.apply({role: (a, info["latency"], opp.decisions - seen)}, now())
            if m.result:
                done.set()

    tasks = [asyncio.create_task(loop(r)) for r in ROLES]
    try:
        await asyncio.wait_for(done.wait(), timeout=m.time_limit)
    except asyncio.TimeoutError:
        m.result, m.t_end = "time", m.time_limit
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
