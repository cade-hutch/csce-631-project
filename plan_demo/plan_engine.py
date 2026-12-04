"""Real-time game where the pursuer moves one decision at a time (as in the real-time demo) and the
evader moves by multi-move plans, carried out one move every `step_time` seconds.

Modes:
- think-then-act: plan (standing still), carry out the whole plan, plan again.
- pipeline: while a plan is being carried out, the next one is already being planned, starting from where
  the current queue will leave the evader (its own moves are deterministic: walls only). At most one
  plan's worth of moves is kept queued ahead, so the evader can move continuously if it plans faster than
  it walks a plan.

Rules and bookkeeping reuse the real-time demo's Match: capture = same cell, and each evader move records
how many pursuer moves happened since the plan it came from was requested ("stale").
"""

import asyncio
import sys
import time
from collections import deque
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / "real_time_demo")]
from rt_engine import Match  # noqa: E402

MODES = ("think-then-act", "pipeline")


async def run_planned(game, m: Match, pursuer, planner, step_time: float, mode: str, plan_len: int, rng):
    """Play one game in wall-clock time. Sets m.started, and on the evader side: plans, plan_latencies, queue."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    t0 = m.started = time.monotonic()
    done = asyncio.Event()
    P, E = m.side["pursuer"], m.side["evader"]
    E.plans, E.plan_latencies, E.queue = 0, [], deque()  # queue of (action, pursuer moves seen at request)

    def now():
        return time.monotonic() - t0

    def move(role, a, latency, stale):
        m.apply({role: (a, latency, stale)}, now())
        if m.result:
            done.set()

    async def pursuer_loop():
        while m.result is None:
            k, seen = m.k(), E.decisions
            P.thinking_since = now()
            try:
                a, info = await pursuer.decide(game, k, "pursuer", rng)
            except Exception as ex:  # noqa: BLE001 - an API error costs time, then it tries again
                P.errors += 1
                P.last_error = f"{type(ex).__name__}: {str(ex)[:60]}"
                await asyncio.sleep(0.5)
                continue
            if m.result is not None:
                return
            move("pursuer", a, info["latency"], E.decisions - seen)

    async def request_plan(start_cell):
        """Plan from start_cell (the evader's position now, or where its queue ends) and the pursuer's position now."""
        k = game.index[(P.pos, start_cell)] if start_cell != P.pos else m.k()
        seen = P.decisions
        E.thinking_since, E.planning = now(), True
        try:
            plan, info = await planner.plan(game, k, "evader", rng)
        except Exception as ex:  # noqa: BLE001
            E.errors += 1
            E.last_error = f"{type(ex).__name__}: {str(ex)[:60]}"
            await asyncio.sleep(0.5)
            return []
        finally:
            E.planning = False
        E.plans += 1
        E.plan_latencies.append(info["latency"])
        if info.get("error"):
            E.errors += 1
            E.last_error = info["error"]
        return [(a, seen) for a in plan]

    async def think_then_act():
        while m.result is None:
            E.queue.extend(await request_plan(E.pos))
            first = True
            while E.queue and m.result is None:
                if not first:
                    await asyncio.sleep(step_time)
                    if m.result is not None:
                        return
                first = False
                a, seen = E.queue.popleft()
                move("evader", a, 0.0, P.decisions - seen)

    async def pipeline():
        async def walk():
            while m.result is None:
                if E.queue:
                    a, seen = E.queue.popleft()
                    move("evader", a, 0.0, P.decisions - seen)
                    await asyncio.sleep(step_time)
                else:
                    await asyncio.sleep(0.005)

        async def plan_ahead():
            while m.result is None:
                if len(E.queue) >= plan_len:
                    await asyncio.sleep(0.005)
                    continue
                end = E.pos
                for a, _ in E.queue:
                    end = int(game.move["evader"][end, a])
                E.queue.extend(await request_plan(end))

        await asyncio.gather(walk(), plan_ahead())

    tasks = [asyncio.create_task(pursuer_loop()),
             asyncio.create_task(think_then_act() if mode == "think-then-act" else pipeline())]
    try:
        await asyncio.wait_for(done.wait(), timeout=m.time_limit)
    except asyncio.TimeoutError:
        m.result, m.t_end = "time", m.time_limit
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
