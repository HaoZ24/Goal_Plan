"""Experiment 4: do the plan and the conveyor belt survive a change of environment?

Experiment 1 repeated in the 21 scenario cells of scenarios.py, with one parameter set for all of them.
Ablations ask what the model needs; a random walk gives the success expected by chance.
Run: python -m experiments.exp4_scenarios [n_arenas]      (other models use half as many arenas)
"""
from .common import mean_sem, n_arenas, run_jobs
from collections import Counter

import numpy as np

from gpcore import PRESETS, readouts as ro, sim
from gpcore.world import distances, simple_tour, tour_costs

from .scenarios import CELLS, arena

CONDITIONS = {
    "B15": PRESETS["B15"],                                   # the standard model
    "Ep5": PRESETS["Ep5"],                                   # another attention form
    "A": PRESETS["A"],                                       # attention without sharpening
    "self": PRESETS["B15"].with_(fwd_self=None),             # standing still earns forward support
    "clamped": PRESETS["elife"],                             # no goal layer: reward clamped on every slot
    "weak": PRESETS["B15"].with_(drive_gain=5.0),            # half the goal drive
    "short shift": PRESETS["B15"].with_(shift_time=1.0),     # half the shift input after a move
}
# Experiments 4 to 9 were run when the weights were lowered by 0.02 in every maze. Keep that, so that they can be
# reproduced; the present default is the condition "B15" + BY_SIZE + "0.25".
CONDITIONS = {name: cfg.with_(inhibition=None) for name, cfg in CONDITIONS.items()}


LOW_FLOOR, BY_SIZE = ", low floor", ", c / N, c = "          # suffixes of a condition, see `config_of`


def config_of(condition):
    """The parameters of a condition. With the suffix LOW_FLOOR the weights are lowered by 0.005, not 0.02;
    with BY_SIZE + "0.25" by 0.25 / N.

    A lowered weight w - f makes a message log(sum_j A r - f sum_j r) vanish below f times the activity of the
    slot: f is a floor. It acts as a fixed inhibition, so it weighs more in a maze with more places."""
    if BY_SIZE in condition:
        name, c = condition.split(BY_SIZE)
        return CONDITIONS[name].with_(inhibition=float(c))
    name = condition.removesuffix(LOW_FLOOR)
    return CONDITIONS[name] if name == condition else CONDITIONS[name].with_(adj_noise=0.0)


def random_walks(world, n_steps, n=400, seed=0):
    """Fraction of random walks that visit all goals; a walk only turns back in a dead end."""
    rng, A = np.random.default_rng(seed), world.adjacency()
    nearby = [[int(j) for j in np.nonzero(A[i])[0] if j != i] for i in range(world.N)]
    done = 0
    for _ in range(n):
        here, last, missing = world.start, -1, set(world.desired_places)
        for _ in range(n_steps):
            options = [j for j in nearby[here] if j != last] or [last]
            here, last = options[rng.integers(len(options))], here
            missing.discard(here)
        done += not missing
    return done / n


def job(cell, seed, condition):
    """One arena, one condition, two noise trials: the first plan, the walk, and the arena's geometry."""
    w = arena(cell, seed)
    A, goals, n_steps = w.adjacency(), w.desired_places, 2 * w.K
    out = sim.execute(w, n_steps, config_of(condition), batch=2, seed=seed, stop_when_done=True)
    plan, locs = out["rP"][0], out["locs"]
    first = np.array([ro.first_visit(locs, g) for g in goals])                 # (goals, B), -1 = never
    costs = tour_costs(w)
    best = min(costs, key=costs.get)                                           # cheapest visiting order
    return dict(cell=cell, seed=seed, condition=condition,
                side=w.side, K=w.K, n_goals=len(goals), route=simple_tour(w), cheapest=costs[best],
                openness=(A.sum() - w.N) / (4 * w.side * (w.side - 1)),        # 1 = no walls
                leg=max(int(distances(A, p)[q]) for p, q in zip((w.start,) + best, best)),        # longest stretch
                claimed=ro.all_claimed(plan, goals), planned=ro.route_planned(plan, A, w.start, goals),
                valid=ro.path_validity(plan, A) == 1, dwell=ro.dwell(plan),
                reached=ro.all_reached(locs, goals), fraction=(first >= 0).mean(0),
                steps=first.max(0), order=np.argsort(first, axis=0).T, costs=list(costs.values()),
                orders=[[goals.index(p) for p in o] for o in costs],
                shift=ro.shift_consistency(out["rP"]), chance=random_walks(w, n_steps) if condition.startswith("B15") else None,
                plan=ro.path(plan), walk=locs.T)


DRIVERS = ("route", "side", "K", "openness", "n_goals")


def drivers(rows, key, names=DRIVERS, n_boot=2000, seed=0):
    """Linear regression of a readout on the geometry, one point per arena.

    Returns {driver: (slope per unit, 95% interval from resampling arenas)}, each with the others held fixed."""
    X = np.array([[1.0] + [r[n] for n in names] for r in rows])
    y, rng = np.array([np.mean(r[key]) for r in rows]), np.random.default_rng(seed)
    draws = [np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in rng.integers(len(y), size=(n_boot, len(y)))]
    slope, (low, high) = np.linalg.lstsq(X, y, rcond=None)[0], np.percentile(draws, [2.5, 97.5], axis=0)
    return {n: (slope[i], low[i], high[i]) for i, n in enumerate(names, 1)}


def failures(rows):
    """Count how trials fail. Returns three Counters:

    plans:    (route length, state of the first plan); a jump is a step between places that are not neighbours
    jumps:    two goals, both planned: is the first jump before, between or after them?
    approach: (first plan was a legal route, steps left to the nearest missed goal at the closest point of the walk)"""
    plans, jumps, approach = Counter(), Counter(), Counter()
    for r in rows:
        w = arena(r["cell"], r["seed"])
        A, goals = w.adjacency(), w.desired_places
        band = "4-6" if r["route"] <= 6 else "7-9" if r["route"] <= 9 else "10-13"
        for plan, planned, walk in zip(r["plan"], r["planned"], r["walk"]):
            jump = np.nonzero(A[plan[:-1], plan[1:]] == 0)[0]                   # slots after which the plan jumps
            missing = [g for g in goals if g not in plan]
            state = "legal route" if planned else "legal, goal missing" if not len(jump) else "jump"
            plans[band, state] += 1
            if state == "jump" and not missing and len(goals) == 2:
                first, second = sorted(plan.index(g) for g in goals)
                jumps["before" if jump[0] < first else "between" if jump[0] < second else "after"] += 1
            missed = [g for g in goals if g not in walk]
            if missed:
                approach[planned, int(min(distances(A, g)[walk].min() for g in missed))] += 1
    return plans, jumps, approach


if __name__ == "__main__":
    n = n_arenas()
    jobs = [(cell, seed, c) for c in CONDITIONS for cell in CELLS for seed in range(n if c == "B15" else n // 2)]
    rows = run_jobs(job, jobs, "exp4_scenarios")
    of = {(cell, c): [r for r in rows if (r["cell"], r["condition"]) == (cell, c)] for cell in CELLS for c in CONDITIONS}

    print(f"standard model, {n} arenas per cell: mean+-sem over arenas\n{'':24s}" +
          "".join(f"{k:>15s}" for k in ("claimed", "planned", "reached", "fraction", "chance")))
    for cell in CELLS:
        print(f"{cell:24s}" + "".join(f"{mean_sem(of[cell, 'B15'], k):>15s}"
                                      for k in ("claimed", "planned", "reached", "fraction", "chance")))
    print(f"\nreached all goals, by model ({n // 2} arenas per cell)\n{'':24s}" + "".join(f"{c:>15s}" for c in CONDITIONS))
    for cell in CELLS:                                       # every model on the same arenas
        print(f"{cell:24s}" + "".join(f"{mean_sem(of[cell, c][:n // 2], 'reached'):>15s}" for c in CONDITIONS))
    standard = [r for r in rows if r["condition"] == "B15" and r["route"] > 0]          # backtrack has no such route
    print("\nchange per unit of each driver, others fixed: slope [95% interval]")
    for key in ("planned", "reached"):
        print(f"{key:10s}" + "  ".join(f"{d} {s:+.3f} [{a:+.3f}, {b:+.3f}]" for d, (s, a, b) in drivers(standard, key).items()))
    plans, jumps, approach = failures(standard)
    print("\nstate of the first plan, by route length")
    for band in ("4-6", "7-9", "10-13"):
        total = sum(n for (b, _), n in plans.items() if b == band)
        print(f"{band:6s}" + "  ".join(f"{state} {n / total:.2f}" for (b, state), n in sorted(plans.items()) if b == band))
    print("first jump, relative to the two goals:", dict(jumps))
    for planned in (True, False):
        print(f"failed walks, first plan {'legal' if planned else 'broken'}: closest approach to a missed goal (steps: trials)",
              {d: n for (p, d), n in sorted(approach.items()) if p == planned})
