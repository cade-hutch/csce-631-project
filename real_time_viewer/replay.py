"""Replay a logged game from results/games.jsonl in the viewer's display. No API calls.

    python replay.py --list                  # the logged games, numbered by line of games.jsonl (from 1)
    python replay.py 51                      # replay game 51
    python replay.py 51 --turn-delay 1.5     # slower turns (default 0.8 s per turn)
    python replay.py 33 --speed 0.5          # a real-time game at half speed
    python replay.py --check                 # replay every game instantly and compare with its log

Turn-based games also show the solver's verdict on each move: a move is unsafe if some reply makes the
mover worse off than V* (within 0.02), as in phase4/quiz.py. The key moments are the ones that give up a
won game: the pursuer leaving a guaranteed hold, or the evader leaving a forced escape. Real-time games
have no turns, so they show V* for the current position only.
Games on maps that were later dropped (9x9_sides, 9x9_corners, 11x11_rooms) can't be replayed.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from rich.console import Group
from rich.live import Live
from rich.text import Text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exit_engine import ROLES, ExitMatch  # noqa: E402
from view import RESULTS, console, render, result_text  # noqa: E402

from exit_maps import MAPS  # noqa: E402  (phase4, path set up by exit_players)
from solutions import load_or_solve  # noqa: E402
from solver_exits import requires_mixing  # noqa: E402

TOL, WON = 0.02, 0.999
THROW = {"pursuer": "gives up the hold", "evader": "throws away the escape"}


def load_games() -> list[dict]:
    return [json.loads(line) for line in (RESULTS / "games.jsonl").read_text().splitlines() if line.strip()]


def steps(g: dict) -> list[dict]:
    """The played moves in order: one {role: entry} per turn, or one entry per move in real time."""
    played = [d for d in g["decisions_log"] if d.get("played")]
    if g["clock"] == "turns":
        by_turn = {}
        for d in played:
            by_turn.setdefault(d["turn"], {})[d["role"]] = d
        return [by_turn[t] for t in sorted(by_turn)]
    return [{d["role"]: d} for d in sorted(played, key=lambda d: d["t"])]


class Replay:
    def __init__(self, g: dict):
        if g["map"] not in MAPS:
            raise SystemExit(f"map {g['map']} was dropped, so this game can't be replayed")
        self.g = g
        self.game, V, X, Y, _ = load_or_solve(g["map"], g.get("pursuer_moves", "8"), g.get("payoff", "escape"))
        if g.get("layout") and list(g["layout"]) != self.game.grid:
            raise SystemExit(f"map {g['map']} has changed since this game was played")
        self.V, self.Q = V, self.game.q_values(V)
        self.eq = {"V": V, "X": X, "Y": Y, "mixed": requires_mixing(V, self.Q)}
        k0 = self.game.state_of(tuple(g["start"]["pursuer"]), tuple(g["start"]["evader"]))
        self.turns = g["clock"] == "turns"
        self.m = ExitMatch(self.game, k0, {r: g["sides"][r]["label"] for r in ROLES}, g["limit"], g["clock"])
        self.m.started = 0.0
        self.args = SimpleNamespace(clock=g["clock"], turn_limit=g["limit"], time_limit=g["limit"])
        self.players = {r: SimpleNamespace(latency_desc="replay") for r in ROLES}
        self.last, self.moments, self.mismatch = "", [], []

    def verdict(self, k: int, role: str, a: int) -> tuple[bool, bool]:
        """(safe, winning): the move keeps V* against every reply; the mover had a won game before it."""
        V = self.V[k]
        if role == "pursuer":
            return self.Q[k, a].min() >= V - TOL, V >= WON
        return self.Q[k, :, a].max() <= V + TOL, V < WON

    def apply(self, step: dict):
        m, G = self.m, self.game
        k = m.k()
        if self.turns:
            d0 = next(iter(step.values()))
            if (list(G.cells[G.states[k][0]]), list(G.cells[G.states[k][1]])) != (list(d0["pursuer"]), list(d0["evader"])):
                self.mismatch.append(f"turn {m.turn + 1}: position differs from the log")
        moves, notes = {}, []
        for role in ROLES if self.turns else step:
            d = step.get(role)
            a = G.actions[role].index(d["move"]) if d else 0   # a failed call made the player stay
            moves[role] = (a, d["latency"] if d else float("nan"), 0)
            if d:
                m.log.append(d)
                if d.get("error"):
                    m.side[role].errors += 1
                    m.side[role].last_error = d["error"]
            if self.turns:
                safe, winning = self.verdict(k, role, a)
                name = G.actions[role][a]
                notes.append(f"{role} {name}: " + ("safe" if safe else "UNSAFE" + (f", {THROW[role]}" if winning else "")))
                if winning and not safe:
                    self.moments.append(f"turn {m.turn + 1}: {role} {name} {THROW[role]}")
        t = max(d["t"] for d in step.values())
        m.apply(moves, t)
        for role in step:
            m.side[role].thinking_since = t
        if self.turns:
            m.turn += 1
            after = {"caught": "caught", "escaped": "escaped"}.get(m.result) or f"{self.V[m.k()]:.2f}"
            self.last = f"turn {m.turn}: V* {self.V[k]:.2f} -> {after}.  " + ";  ".join(notes)

    def finish(self):
        m, g = self.m, self.g
        if m.result is None and g["result"] == "time":
            m.result, m.t_end = "time", g["t_end"]
        if m.result != g["result"] or (self.turns and m.turn != g["turns"]):
            self.mismatch.append(f"the replay ended {m.result} at turn {m.turn}, the log says {g['result']}"
                                 + (f" at turn {g['turns']}" if self.turns else ""))

    def view(self, now: float, title: str):
        lines = []
        if self.turns:
            lines.append(Text(self.last or "solver verdicts appear after each turn", "dim" if not self.last else ""))
            lines.append(Text("key moments: " + ("; ".join(self.moments) if self.moments else "none yet"),
                              "bold magenta" if self.moments else "dim"))
        else:
            lines.append(Text("real time: no turns, so no per-move verdicts; V* is for the current position", "dim"))
        return Group(render(self.m, self.game, now, title, self.players, self.eq, self.args), Text(""), *lines)


def title_of(n: int, g: dict) -> str:
    pr = g.get("prompt") or {}
    extras = [f"memory {pr['memory']}" if pr.get("memory") else "", "hints" if pr.get("hints") else "",
              "distances" if pr.get("distances") else ""]
    return (f"REPLAY game {n} ({g['when'][:16].replace('T', ' ')})  ·  {g['map']}  ·  "
            f"{'turns' if g['clock'] == 'turns' else 'real time'}  ·  equilibrium: evader escapes "
            f"{g['equilibrium_start']['escape_30_steps']:.0%}" + "".join(f"  ·  {x}" for x in extras if x))


def play(n: int, g: dict, turn_delay: float, speed: float):
    r = Replay(g)
    title = title_of(n, g)
    with Live(r.view(0.0, title), console=console, auto_refresh=False) as live:
        time.sleep(1.0)
        prev = 0.0
        for step in steps(g):
            t = max(d["t"] for d in step.values())
            if r.turns:
                r.apply(step)
                live.update(r.view(t, title), refresh=True)
                time.sleep(turn_delay)
            else:
                while prev < t:   # let the clock run between moves
                    time.sleep(min(0.05, (t - prev) / speed))
                    prev = min(t, prev + 0.05 * speed)
                    live.update(r.view(prev, title), refresh=True)
                r.apply(step)
                live.update(r.view(t, title), refresh=True)
            if r.m.result:
                break
        r.finish()
        live.update(r.view(r.m.t_end or 0.0, title), refresh=True)
    sides = "; ".join(f"{role} {g['sides'][role]['label']}: {g['sides'][role]['decisions']} moves" for role in ROLES)
    console.print(f"\n{result_text(r.m, r.args)}.  {sides}")
    for x in r.mismatch:
        console.print(f"warning: {x}", style="yellow")


def describe(n: int, g: dict) -> str:
    sd, pr, llm = g["sides"], g.get("prompt") or {}, g.get("llm") or {}
    who = {r: sd[r]["label"] for r in ROLES}
    when = f"turn {g['turns']}" if g["clock"] == "turns" else f"{g['t_end']:.1f}s"
    opts = ",".join(x for x in (f"memory {pr['memory']}" if pr.get("memory") else "",
                                "hints" if pr.get("hints") else "", "distances" if pr.get("distances") else "") if x)
    ok = "" if g["map"] in MAPS else "  (map dropped: can't replay)"
    return (f"{n:>3}  {g['when'][5:16].replace('T', ' ')}  {g['map']:<11} {g['clock']:<5}  P {who['pursuer']:<20} "
            f"E {who['evader']:<26} {g['result']:<7} {when:<8} {opts}{ok}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game", nargs="?", type=int, help="game number (line of results/games.jsonl, from 1)")
    ap.add_argument("--list", action="store_true", help="list the logged games")
    ap.add_argument("--check", action="store_true", help="replay every game instantly and compare with its log")
    ap.add_argument("--turn-delay", type=float, default=0.8, help="turns clock: seconds per turn (default 0.8)")
    ap.add_argument("--speed", type=float, default=1.0, help="real-time games: playback speed (default 1)")
    args = ap.parse_args()
    games = load_games()
    if args.list or (args.game is None and not args.check):
        print("\n".join(describe(n, g) for n, g in enumerate(games, 1)))
        return
    if args.check:
        bad = 0
        for n, g in enumerate(games, 1):
            if g["map"] not in MAPS:
                continue
            r = Replay(g)
            for step in steps(g):
                r.apply(step)
                if r.m.result:
                    break
            r.finish()
            bad += bool(r.mismatch)
            print(f"game {n}: " + ("; ".join(r.mismatch) if r.mismatch else "matches the log")
                  + (f"   key moments: {'; '.join(r.moments)}" if r.moments else ""))
        raise SystemExit(1 if bad else 0)
    if not 1 <= args.game <= len(games):
        raise SystemExit(f"no game {args.game}: there are {len(games)} (see --list)")
    try:
        play(args.game, games[args.game - 1], args.turn_delay, args.speed)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
