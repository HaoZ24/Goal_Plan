"""Experiment 2: does value decide which goal is visited first, or only which goal is kept?

(a) Symmetric arena: both visiting orders cost the same, so only value can break the tie.
(b) Random arenas, each run twice with the two values swapped. A preference for one place then
    cancels, and P(higher value first) differs from 0.5 only if value matters. P(cheaper order)
    asks directly whether geometry decides: did the agent take the shorter of the two tours?
Run: python -m experiments.exp2_value_order [n_arenas]
"""
from .common import n_arenas, run_jobs
import numpy as np

from gpcore import Config, readouts as ro, sim
from gpcore.world import bench_suite, open_arena, order_asymmetry

SYMMETRIC_GAPS = (-0.4, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4)   # value of goal A minus goal B
BENCH_GAPS = (0.1, 0.2, 0.4)                                           # higher minus lower value


def job(part, world, gap, seed):
    """One arena with values 0.6 +- gap / 2 for goals A and B; the order in the plan and in the walk."""
    world = world.with_values(0.6 + gap / 2, 0.6 - gap / 2)
    out = sim.execute(world, 2 * world.K, Config(), seed=seed)
    slot_a, slot_b = [ro.goal_slot(out["rP"][0], g) for g in world.desired_places]        # -1 = not planned
    step_a, step_b = [ro.first_visit(out["locs"], g) for g in world.desired_places]       # -1 = not reached
    return dict(part=part, arena=world.name, gap=gap, seed=seed, asymmetry=order_asymmetry(world),
                claimed=(slot_a >= 0) & (slot_b >= 0), plan_a_first=slot_a < slot_b,
                reached_a=step_a >= 0, reached_b=step_b >= 0, walk_a_first=step_a < step_b)


def fraction(hits):
    """'fraction (number of trials)', or a dash if there is no trial."""
    return f"{np.mean(hits):.2f} ({len(hits)})" if len(hits) else "-"


def summarise(rows):
    """Pool the trials of `rows`. All fractions but `claimed` and `both` are conditional:
    orders on trials that contain both goals, `kept high` on trials that reached exactly one."""
    def pool(value):
        """Concatenate value(row), one entry per trial, over the rows."""
        return np.concatenate([np.broadcast_to(value(r), len(r["claimed"])) for r in rows])

    claimed, a, b = [pool(lambda r: r[k]) for k in ("claimed", "reached_a", "reached_b")]
    a_high = pool(lambda r: r["gap"] > 0)                              # does goal A have the higher value?
    asymmetry = pool(lambda r: r["asymmetry"])                         # > 0: visiting A first is shorter
    plan_a, walk_a = pool(lambda r: r["plan_a_first"]), pool(lambda r: r["walk_a_first"])
    both, one = a & b, a ^ b
    return {"claimed": fraction(claimed), "both": fraction(both),
            "A first|plan": fraction(plan_a[claimed]), "A first|walk": fraction(walk_a[both]),
            "high first|plan": fraction((plan_a == a_high)[claimed]),
            "high first|walk": fraction((walk_a == a_high)[both]),
            "cheaper|walk": fraction((walk_a == (asymmetry > 0))[both & (asymmetry != 0)]),
            "kept high": fraction((a == a_high)[one])}


def table(groups, columns):
    """Print one line per (label, rows) pair, with the chosen columns of `summarise`."""
    print(f"{'':22s}" + "".join(f"{c:>18s}" for c in columns))
    for label, rows in groups:
        if rows:
            stats = summarise(rows)
            print(f"{label:22s}" + "".join(f"{stats[c]:>18s}" for c in columns))


if __name__ == "__main__":
    n = n_arenas()
    symmetric = open_arena(side=5, K=7, start=0, places=(2, 10), values=(0.6, 0.6))
    jobs = [("symmetric", symmetric, gap, seed) for gap in SYMMETRIC_GAPS for seed in range(4)]
    jobs += [("bench", w, sign * gap, 0) for gap in BENCH_GAPS for w in bench_suite(n) for sign in (1, -1)]
    rows = run_jobs(job, jobs, f"exp2_value_order_n{n}")

    print("(a) symmetric arena; fraction (number of trials)")
    table([(f"gap A-B {g:+.2f}", [r for r in rows if r["part"] == "symmetric" and r["gap"] == g])
           for g in SYMMETRIC_GAPS], ["claimed", "A first|plan", "both", "A first|walk"])
    print("\n(b) random arenas, values swapped; fraction (number of trials)")
    table([(f"gap {g} {'equal' if tie else 'unequal'} cost",
            [r for r in rows if r["part"] == "bench" and abs(r["gap"]) == g and (r["asymmetry"] == 0) == tie])
           for g in BENCH_GAPS for tie in (True, False)],
          ["claimed", "high first|plan", "both", "high first|walk", "cheaper|walk", "kept high"])
