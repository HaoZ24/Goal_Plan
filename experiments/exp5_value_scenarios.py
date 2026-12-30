"""Experiment 5: what do value and geometry decide, over many environments?

Experiment 2 on mixed two-goal forks (`scenarios.population`). Every arena is run twice with the values
swapped, so that a preference for a place cancels.
long:  K leaves room for both goals. Which goal comes first, the higher value or the shorter tour?
short: K leaves room for either goal but not for both, on purpose. Which one does the plan take,
       the higher value or the nearer one?
Run: python -m experiments.exp5_value_scenarios [n_arenas] [winding] [low_floor]     (n with equal tour costs and n with unequal)
"""
from .common import n_arenas, ratio, run_jobs
from dataclasses import replace
import sys

import numpy as np

from gpcore import readouts as ro, sim
from gpcore.world import distances, order_asymmetry

from .exp4_scenarios import LOW_FLOOR, config_of
from .scenarios import population

GAPS = (0.1, 0.2, 0.4)                                       # higher minus lower value; 0.1 = 1 nat of drive


def shorten(world):
    """The same arena with a plan that just reaches the farther goal. In a fork, both do not fit."""
    far = max(distances(world.adjacency(), world.start)[world.desired_places])
    return replace(world, K=int(far) + 1, name=world.name + "_short")


def job(world, gap, walk, condition="B15"):
    """One arena with values 0.6 +- gap / 2 for goals A and B (gap < 0: B is higher), two noise trials."""
    w = world.with_values(0.6 + gap / 2, 0.6 - gap / 2)
    goals, d = w.desired_places, distances(w.adjacency(), w.start)
    out = sim.execute(w, 2 * w.K if walk else 0, config_of(condition), batch=2, stop_when_done=True)
    slot = np.array([ro.goal_slot(out["rP"][0], g) for g in goals])            # (2, B), -1 = not planned
    step = np.array([ro.first_visit(out["locs"], g) for g in goals])           # (2, B), -1 = not reached
    return dict(arena=world.name, gap=gap, walk=walk, K=w.K, side=w.side,
                extra_steps_b_first=order_asymmetry(w), extra_steps_to_b=int(d[goals[1]] - d[goals[0]]),
                slot=slot, step=step, plan=ro.path(out["rP"][0]))


def outcome(row, key):
    """From `slot` or `step` of a row, per trial: (both goals?, exactly one?, A first or the only one?)."""
    a, b = np.array(row[key])
    return (a >= 0) & (b >= 0), (a >= 0) ^ (b >= 0), np.where((a >= 0) & (b >= 0), a < b, a >= 0)


def table(title, groups, columns):
    """One line per (label, rows). A column is (name, hit, among), both functions of a row; see `ratio`."""
    print(f"\n{title}\n{'':26s}" + "".join(f"{name:>26s}" for name, *_ in columns))
    for label, rows in groups:
        print(f"{label:26s}" + "".join(f"{ratio(rows, hit, among):>26s}" for _, hit, among in columns))


if __name__ == "__main__":
    n = n_arenas()
    winding = "winding" in sys.argv                          # arenas in which walls dictate the route
    worlds = population(n, True, winding) + population(n, False, winding)
    jobs = [(w, s * g, True) for g in GAPS for w in worlds for s in (1, -1)]
    jobs += [(shorten(w), s * g, False) for g in GAPS for w in worlds for s in (1, -1)]
    low = "low_floor" in sys.argv                            # weights lowered less, see exp4_scenarios.config_of
    rows = run_jobs(job, [(*j, "B15" + LOW_FLOOR) for j in jobs] if low else jobs,
                    "exp5_value_" + ("winding" if winding else "scenarios") + "_low_floor" * low)

    both, one, a_wins = [lambda r, key, i=i: outcome(r, key)[i] for i in range(3)]
    everything = lambda r: np.ones(2, bool)
    high_is_a = lambda r: r["gap"] > 0
    for key, name in (("slot", "first plan"), ("step", "walk")):
        columns = [("both goals", lambda r: both(r, key), everything),
                   ("higher value first", lambda r: a_wins(r, key) == high_is_a(r), lambda r: both(r, key)),
                   ("shorter tour", lambda r: a_wins(r, key) == (r["extra_steps_b_first"] > 0),
                    lambda r: both(r, key) & (r["extra_steps_b_first"] != 0)),
                   ("if one, the higher", lambda r: a_wins(r, key) == high_is_a(r), lambda r: one(r, key))]
        groups = [(f"gap {g}, tours differ {low}-{high}",
                   [r for r in rows if r["walk"] and abs(r["gap"]) == g and low <= abs(r["extra_steps_b_first"]) <= high])
                  for g in GAPS for low, high in ((0, 0), (1, 2), (3, 99))]
        table(f"long plan, {name}: fraction [95% interval] (arenas)", groups, columns)
    columns = [("both goals", lambda r: both(r, "slot"), everything),
               ("exactly one", lambda r: one(r, "slot"), everything),
               ("if one, the higher", lambda r: a_wins(r, "slot") == high_is_a(r), lambda r: one(r, "slot")),
               ("if one, the nearer", lambda r: a_wins(r, "slot") == (r["extra_steps_to_b"] > 0),
                lambda r: one(r, "slot") & (r["extra_steps_to_b"] != 0))]
    groups = [(f"gap {g}, distance {low}-{high}", [r for r in rows if not r["walk"] and abs(r["gap"]) == g
                                                  and low <= abs(r["extra_steps_to_b"]) <= high])
              for g in GAPS for low, high in ((0, 0), (1, 2), (3, 99))]
    table("short plan: fraction [95% interval] (arenas)", groups, columns)
