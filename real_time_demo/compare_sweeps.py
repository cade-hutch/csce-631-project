"""Compare the LLM evader with the no-intelligence controls on the same maps (from saved sweep games).

    python compare_sweeps.py --layout mazes --time-limit 30

The controls are `still` (never moves) and `wander` (random moves), at the LLM's speed. Survival the
controls also get means Jev got lost; the LLM's edge is survival above the best control. The per-map
table shows, maze by maze, whether the LLM survives only where the controls do.
"""

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONTROLS = ("still", "wander")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evader_name(path: Path, layout: str) -> str:
    tag = path.stem.removeprefix(f"size_sweep_{layout}_")
    kind = tag.split("-")[0]
    return kind if kind in CONTROLS else f"llm ({tag.split('-', 1)[1].rsplit('-', 1)[0]})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="mazes")
    ap.add_argument("--time-limit", type=float, default=30.0)
    args = ap.parse_args()

    data = {}
    for path in sorted(RESULTS.glob(f"size_sweep_{args.layout}_*.jsonl")):
        rows = [r for r in load(path) if r["time_limit"] == args.time_limit]
        if rows:
            data[evader_name(path, args.layout)] = {(r["size"], r["game"]): r for r in rows}
    if not data:
        raise SystemExit(f"no saved {args.layout} games with a {args.time_limit:g} s limit in {RESULTS}")
    evaders = sorted(data, key=lambda n: (n in CONTROLS, n))  # LLM first, then the controls
    sizes = sorted({s for games in data.values() for s, _ in games})
    W = 20

    print(f"\n{args.layout} maps, Jev pursuer, {args.time_limit:g} s limit: evader survived (median end)")
    print(f"  {'map':<8}" + "".join(f"{e:>{W}}" for e in evaders) + f"{'LLM - best control':>{W + 2}}")
    for size in sizes:
        cells, rate = [], {}
        for e in evaders:
            rs = [r for (s, _), r in data[e].items() if s == size]
            if not rs:
                cells.append("-")
                continue
            surv = sum(r["result"] == "time" for r in rs)
            rate[e] = surv / len(rs)
            cells.append(f"{surv}/{len(rs)} ({statistics.median(r['t_end'] for r in rs):.1f}s)")
        llm = [e for e in rate if e not in CONTROLS]
        ctrl = [rate[e] for e in rate if e in CONTROLS]
        edge = f"{rate[llm[0]] - max(ctrl):+.0%}" if llm and ctrl else "-"
        print(f"  {f'{size}x{size}':<8}" + "".join(f"{c:>{W}}" for c in cells) + f"{edge:>{W + 2}}")

    print("\nPer map (same map for every evader): SURVIVED, or the time Jev caught it")
    print(f"  {'map':<8}{'maze':>5}" + "".join(f"{e:>{W}}" for e in evaders))
    for size in sizes:
        for g in sorted({g for games in data.values() for s, g in games if s == size}):
            cells = []
            for e in evaders:
                r = data[e].get((size, g))
                cells.append("-" if r is None else "SURVIVED" if r["result"] == "time" else f"{r['t_end']:.1f}s")
            print(f"  {f'{size}x{size}':<8}{g:>5}" + "".join(f"{c:>{W}}" for c in cells))


if __name__ == "__main__":
    main()
