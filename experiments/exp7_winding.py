"""Experiment 7: do the answers of experiment 4 survive when space dictates the route?

In most arenas of experiment 4 a goal can be approached almost straight, whatever the walls. Here open rooms
are joined by corridors one place wide, and the walls make the tour at least 40% longer (scenarios.SPACE_CELLS).
Such tours are also compared with straight ones in the same kind of maze, and with the 10x10 arenas of
experiment 4, at the same route length: otherwise constraint and length would be confounded.
Run: python -m experiments.exp7_winding [n_arenas]     (after exp4_scenarios; experiment 8 compares the models)
"""
from .common import mean_sem, n_arenas, run_jobs
import numpy as np

from gpcore.world import route_geometry

from .exp4_scenarios import drivers, failures, job
from .scenarios import CELLS, SPACE_CELLS, arena

OLD = ("side 10, route 7-9", "side 10, route 10-13")         # rows taken from experiment 4
GEOMETRY = ("detour", "turns", "options", "forced")


def with_geometry(rows):
    """The rows, each with the entries of `route_geometry` for its arena."""
    return [r | route_geometry(arena(r["cell"], r["seed"])) for r in rows]


def narrowness(rows):
    """Is a plan torn at narrow places? Share of places with at most two open sides, in first plans with a jump:
    at the two ends of the jumps, and at all places of these plans.  Returns both shares and the number of plans."""
    ends, everywhere = [], []
    for r in rows:
        A = arena(r["cell"], r["seed"]).adjacency()
        narrow = A.sum(1) - 1 <= 2                           # the diagonal of A is one
        for plan in np.array(r["plan"]):
            jumps = np.nonzero(A[plan[:-1], plan[1:]] == 0)[0]
            if len(jumps):
                ends.append(np.mean([narrow[plan[jumps]], narrow[plan[jumps + 1]]]))
                everywhere.append(narrow[plan].mean())
    return np.mean(ends), np.mean(everywhere), len(ends)


if __name__ == "__main__":
    n = n_arenas()
    rows = run_jobs(job, [(c, seed, "B15") for c in SPACE_CELLS for seed in range(n)], "exp7_winding")
    old = run_jobs(job, [(c, seed, "B15") for c in OLD for seed in range(n)], "exp4_scenarios")
    cells = list(OLD) + list(SPACE_CELLS)
    standard = with_geometry(old + rows)

    columns = GEOMETRY + ("planned", "reached", "chance")
    print(f"standard model, {n} arenas per cell: mean+-sem over arenas\n{'':32s}" + "".join(f"{k:>15s}" for k in columns))
    for c in cells:
        print(f"{c:32s}" + "".join(f"{mean_sem([r for r in standard if r['cell'] == c], k):>15s}" for k in columns))
    forks = [r for r in standard if r["n_goals"] == 2 and "same path" not in r["cell"] and "slack" not in r["cell"]]
    print(f"\n{len(forks)} two-goal forks: change per unit of each driver, others fixed: slope [95% interval]")
    for key in ("planned", "reached"):
        print(f"{key:10s}" + "  ".join(f"{d} {s:+.3f} [{a:+.3f}, {b:+.3f}]"
                                       for d, (s, a, b) in drivers(forks, key, ("route",) + GEOMETRY).items()))
    for name, group in (("old 10x10", [r for r in standard if r["cell"] in CELLS]),
                        ("winding", [r for r in standard if r["cell"] not in CELLS and "straight" not in r["cell"]])):
        plans, jumps, approach = failures(group)
        print(f"\n{name}: first plans {dict(plans)}\n  first jump relative to the goals {dict(jumps)}\n"
              f"  (first plan legal, closest approach to a missed goal) {dict(sorted(approach.items()))}")
        print("  narrow places at the ends of a jump %.2f, anywhere in these plans %.2f (%d plans)" % narrowness(group))
