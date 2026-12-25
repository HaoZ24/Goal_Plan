"""Experiment 1, the conveyor belt: does the plan survive the agent's own movement?

The goal input stays fixed while the agent takes 2K steps of its own plan, relaxing after each.
Compares attention forms, with and without forward self-support (`fwd_self`).
Run: python -m experiments.exp1_belt [n_arenas]
"""
from .common import mean_sem, n_arenas, run_jobs
from gpcore import PRESETS, readouts as ro, sim
from gpcore.world import bench_suite

CONDITIONS = {name: PRESETS[name] for name in ("B15", "Ep5", "A", "P5")}
CONDITIONS |= {f"{name}_self": PRESETS[name].with_(fwd_self=None) for name in ("B15", "Ep5")}
READOUTS = ("reached", "claimed", "chain", "valid", "dwell")


def job(world, condition):
    """One arena, one condition: did the walk reach both goals, and how good was the first plan?"""
    out = sim.execute(world, 2 * world.K, CONDITIONS[condition])
    plan, goals, A = out["rP"][0], world.desired_places, world.adjacency()      # plan before any move
    return dict(arena=world.name, condition=condition,
                reached=ro.all_reached(out["locs"], goals),
                claimed=ro.all_claimed(plan, goals),
                chain=ro.self_avoiding_chain(plan, A, world.start, goals),
                valid=ro.path_validity(plan, A),
                dwell=ro.dwell(plan))


if __name__ == "__main__":
    n = n_arenas()
    rows = run_jobs(job, [(w, c) for c in CONDITIONS for w in bench_suite(n)], f"exp1_belt_n{n}")
    print(f"{'condition':10s}" + "".join(f"{k:>15s}" for k in READOUTS))
    for c in CONDITIONS:
        print(f"{c:10s}" + "".join(f"{mean_sem([r for r in rows if r['condition'] == c], k):>15s}" for k in READOUTS))
