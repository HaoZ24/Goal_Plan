"""Experiment 17: does the settled attention step prefer good plans, or does it only keep the plan that formed?

start: the "messages" model on held-out scattered mazes, from three starting states: uniform (the usual one), written on the
  best route, or written on a random legal route. A written state has 0.95 on the route and 0.05 spread over all places. This
  is a diagnosis: the best route is computed outside the model.
scale: exp16 says that beta c / V counts. With c fixed at 1, is a very weak or strong goal a problem, and does c ~ V repair it?
Run: python -m experiments.exp17_choice      (about 3 minutes)
"""
from .common import run_jobs
from itertools import permutations

import numpy as np

from gpcore import readouts as ro
from gpcore.world import all_distances

from .exp11_subsets import policies, world
from .exp12_breaks import held_out
from .exp13_directions import interval
from .exp15_attention import VARIANTS, Attention, plan_job
from .exp16_phase import MEAN_VALUE, TASKS

SCALE = {(g, c): f"gain {g}, c {c}" for g, c in ((2.5, 1.0), (2.5, 0.25), (10.0, 1.0), (40.0, 1.0), (40.0, 4.0))}
VARIANTS |= {name: dict(cost=c, config=dict(drive_gain=g)) for (g, c), name in SCALE.items()}


def best_route(w, subset):
    """Shortest legal tour through `subset`; steps left over go back and forth at its end."""
    A, D = w.adjacency(), all_distances(w.adjacency())
    order = min(permutations(subset), key=lambda o: sum(D[a, b] for a, b in zip((w.start,) + o, o)))
    p = [w.start]
    for g in order:
        while p[-1] != g:
            p.append(next(j for j in np.nonzero(A[p[-1]])[0] if D[j, g] == D[p[-1], g] - 1))
    end = p[-1], next(j for j in np.nonzero(A[p[-1]])[0] if j != p[-1])
    return p + [end[(k + 1) % 2] for k in range(w.K - len(p))]


def random_route(w, rng):
    """Random legal steps, turning back only in a dead end."""
    A, p = w.adjacency(), [w.start]
    while len(p) < w.K:
        near = [j for j in np.nonzero(A[p[-1]])[0] if j != p[-1]]
        p.append(rng.choice([j for j in near if j not in p[-2:-1]] or near))
    return p


def start_job(side, i, start):
    w = world(side, i, 1 / 2, None)
    chosen, _, worth = policies(side, i, 1 / 2, None)
    A, goals, m = w.adjacency(), set(w.desired_places), Attention(w, {}, seed=i)
    route = [] if start == "uniform" else best_route(w, chosen["best"][0]) if start == "best" else random_route(w, np.random.default_rng(i))
    if route:
        r = np.full((2, w.K, w.N), 0.05 / w.N)
        r[:, np.arange(w.K), route] += 0.95
        m.r, m.z = r, np.log(r)
        m.zF = m.zB = m.z
    m.relax()
    plans, had = ro.path(m.r), goals & set(route)
    legal = [bool((A[p[:-1], p[1:]] > 0).all()) for p in plans]
    got = [frozenset(goals & set(p.tolist())) for p in plans]
    return dict(side=side, i=i, start=start, legal=legal, worth=[worth(g) if ok else 0.0 for g, ok in zip(got, legal)],
                had=len(had), kept=[len(had & g) for g in got], gained=[len(g - had) for g in got])


if __name__ == "__main__":
    mazes = held_out(40)
    rows = run_jobs(start_job, [(s, i, x) for s in (7, 10) for x in ("uniform", "best", "random") for i in mazes], "exp17_start")
    for s in (7, 10):
        for x in ("uniform", "best", "random"):
            of = [r for r in rows if (r["side"], r["start"]) == (s, x)]
            total = lambda k: int(sum(np.sum(r[k]) for r in of))
            print(f"{s}x{s}, start {x:8s} legal {np.mean([r['legal'] for r in of]):.2f}, value / best (broken = 0) {np.mean([r['worth'] for r in of]):.2f}"
                  + (f"; rewards on the written route {2 * total('had')}, kept {total('kept')}, new {total('gained')}" if x != "uniform" else ""))

    rows = run_jobs(plan_job, [(*t, i, n) for n in SCALE.values() for t in TASKS for i in mazes], "exp17_scale")
    worth = {(r["name"], r["task"], r["side"], r["i"]): np.mean(r["worth"]) for r in rows}
    print("\nvalue; columns", TASKS)
    for (g, c), n in SCALE.items():
        print(f"  V {g * MEAN_VALUE:4.1f}, c {c}: " + " ".join(f"{np.mean([worth[(n, *t, i)] for i in mazes]):.2f}" for t in TASKS))
    for g, c in ((2.5, 0.25), (40.0, 4.0)):
        print(f"  V {g * MEAN_VALUE:4.1f}, c ~ V minus c = 1: " + ", ".join(interval([worth[(SCALE[g, c], *t, i)] - worth[(SCALE[g, 1.0], *t, i)] for i in mazes]) for t in TASKS))
