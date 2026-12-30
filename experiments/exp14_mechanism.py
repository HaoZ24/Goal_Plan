"""Experiment 14: a look inside the two goal-plan mechanisms, "activity" and "messages".

claims: scattered rewards, half of the full tour, held-out mazes. During the relaxation, which slot holds which reward,
        and can the slots in between connect them? A claim (r > 0.5 at a reward) cannot be connected to the previous one
        if the steps between the two slots are fewer than the distance, or of the wrong parity (standing still earns no
        forward support, so a legal plan moves at every step).
slack:  the two-goal task with 0, 2 or 4 more slots. Is the second goal missed because the plan has no room to spare?
broken: do broken plans hold claims that cannot be connected? If not, the slots are undecided between legal routes, and
        the most active place of each slot mixes them. How good is the best legal route under the same rates?
drops:  two goals on 10x10, "messages". Was a missed goal held before, when was it given up, and did a slot come back?
Run: python -m experiments.exp14_mechanism     (about 10 minutes; the figures are in mechanism_figures.py)
"""
from dataclasses import dataclass, replace

from .common import mean_sem, run_jobs

import numpy as np

from gpcore import PRESETS, GoalPlanModel, readouts as ro
from gpcore.dataset import load
from gpcore.world import Goal, World, all_distances

from .exp11_subsets import policies, world
from .exp12_breaks import SIDES, best_path, held_out

NAMES, TIMES = ("activity", "messages"), (10, 25, 50, 100, 200, 400, 800, 1200)


@dataclass
class Corridor(World):
    """`side` places in a row and nothing else, so that a slot is one column of a picture."""
    @property
    def N(self):
        return self.side

    def adjacency(self):
        i = np.arange(self.side)
        return (abs(i[:, None] - i) <= 1).astype(float)


def corridor(length, K, start, places, value=0.6):
    return Corridor("corridor", length, K, start, [Goal(p, value) for p in places], np.zeros((length, 4)))


def inside(m):
    """The quantities of the mechanism in the current state, each (B, K, N): F, B, their product m normalised over
    places, the share a, the rate r."""
    inp, (fwd, bwd) = m.constant_input(), m.messages()
    x = inp + fwd + bwd
    top = x.max(-1, keepdims=True)
    return dict(F=np.exp(fwd), B=np.exp(bwd), m=np.exp(x - top) / np.exp(x - top).sum(-1, keepdims=True),
                a=np.exp(m.share(inp, fwd, bwd)), r=m.r.copy())


def claims(r, start, goals):
    """[(slot, place)] of one trial (K, N): the start, and every reward in every slot that holds it, in slot order."""
    return [(0, start)] + [(k, g) for k in range(1, len(r)) for g in goals if r[k, g] > 0.5]


def misfits(held, D):
    """Neighbouring claims that no legal path of the given number of steps connects."""
    return [(p, q) for p, q in zip(held[:-1], held[1:]) if D[p[1], q[1]] > q[0] - p[0] or (q[0] - p[0] - D[p[1], q[1]]) % 2]


def claims_job(side, i, name):
    w = world(side, i, 1 / 2, None)
    A, goals = w.adjacency(), w.desired_places
    D, m, rows = all_distances(A), GoalPlanModel(w, PRESETS[name], batch=2, seed=i), []
    for before, now in zip((0,) + TIMES, TIMES):
        m.relax(now - before)
        rows.append([claims(r, w.start, goals) for r in m.r])
    held = [[[tuple(map(int, c)) for c in trial] for trial in at] for at in rows]            # [time][trial] -> claims
    bad = [[misfits(trial, D) for trial in at] for at in held]
    return dict(side=side, i=i, name=name, n_held=[[len(t) - 1 for t in at] for at in held],
                misfit=[[len(t) > 0 for t in at] for at in bad], broken=ro.path_validity(m.r, A) < 1,
                # misfitting pairs at each time, and how many of them are both still there at the end
                pairs=[[len(t) for t in at] for at in bad],
                kept=[[sum(p in held[-1][b] and q in held[-1][b] for p, q in t) for b, t in enumerate(at)] for at in bad])


def slack_job(side, i, name, extra):
    w = load(side)[i]
    w = replace(w, K=w.K + extra)
    m = GoalPlanModel(w, PRESETS[name], batch=2, seed=i)
    m.relax()
    A, goals = w.adjacency(), w.desired_places
    return dict(side=side, i=i, name=name, extra=extra, broken=ro.path_validity(m.r, A) < 1, listed=ro.all_claimed(m.r, goals),
                planned=ro.route_planned(m.r, A, w.start, goals))


def broken_job(side, i, share, name):
    w = world(side, i, share, None)
    A, goals = w.adjacency(), w.desired_places
    D = all_distances(A)
    m, out = GoalPlanModel(w, PRESETS[name], batch=2, seed=i), dict(broken=[], misfit=[], worth_of_route=[])
    m.relax()
    _, _, worth = policies(side, i, share, None)
    for r in m.r:
        p = r.argmax(-1)
        out["broken"].append(bool((A[p[:-1], p[1:]] == 0).any()))
        out["misfit"].append(len(misfits(claims(r, w.start, goals), D)) > 0)
        route = best_path(np.log(r + 1e-12), A, w.start)
        out["worth_of_route"].append(worth(frozenset(route.tolist()) & set(goals)))
    return dict(side=side, i=i, share=share, name=name, **out)


def drops_job(side, i, every=25):
    w = load(side)[i]
    m, held = GoalPlanModel(w, PRESETS["messages"], batch=2, seed=i), []
    for _ in range(m.cfg.iters // every):
        m.relax(every)
        held.append(m.r[:, :, w.desired_places].max(1) > 0.5)                                # (trial, goal)
    return dict(side=side, i=i, every=every, held=np.array(held).transpose(1, 2, 0),
                in_plan=[[g in p for g in w.desired_places] for p in ro.path(m.r)],
                near=[g == min(w.desired_places, key=lambda g: all_distances(w.adjacency())[w.start, g]) for g in w.desired_places])


if __name__ == "__main__":
    rows = run_jobs(claims_job, [(s, i, n) for s in SIDES for n in NAMES for i in held_out(60)], "exp14_claims")
    print(f"iterations {TIMES}\n(1) share of trials in which two neighbouring claims cannot be connected\n"
          "(2) rewards held\n(3) share of the misfitting pairs of that moment that are both still held at the end")
    for s in SIDES:
        for n in NAMES:
            g = [r for r in rows if (r["side"], r["name"]) == (s, n)]
            mean = lambda k: np.mean([r[k] for r in g], (0, 2))
            pairs, kept = (np.sum([r[k] for r in g], (0, 2)) for k in ("pairs", "kept"))
            print(f"{s}x{s} {n}: (1) {mean('misfit').round(2)}  (2) {mean('n_held').round(2)}\n     (3) "
                  + "  ".join(f"{k}/{p}" for k, p in zip(kept, pairs)))
    rows = run_jobs(slack_job, [(s, i, n, x) for s in (7, 10) for n in NAMES for x in (0, 2, 4) for i in held_out(40)], "exp14_slack")
    print("\ntwo goals, first plan, with more slots")
    for key in dict.fromkeys((r["side"], r["name"], r["extra"]) for r in rows):
        g = [r for r in rows if (r["side"], r["name"], r["extra"]) == key]
        print(f"{key[0]}x{key[0]} {key[1]} +{key[2]}: " + "  ".join(f"{c} {mean_sem(g, c)}" for c in ("broken", "listed", "planned")))

    rows = run_jobs(broken_job, [(s, i, x, n) for x in (1 / 3, 1 / 2) for s in SIDES for n in NAMES for i in held_out(60)], "exp14_broken")
    print("\nbroken first plans: with claims that cannot be connected, and value / best of the best legal route under the same rates")
    for key in dict.fromkeys((r["share"], r["side"], r["name"]) for r in rows):
        t = [(u, v) for r in rows if (r["share"], r["side"], r["name"]) == key for b, u, v in zip(r["broken"], r["misfit"], r["worth_of_route"]) if b]
        print(f"{key[0]:.2f} {key[1]}x{key[1]} {key[2]:9s} broken {len(t):3d} of 120, misfit {sum(u for u, _ in t):3d}, "
              f"route {np.mean([v for _, v in t]):.2f}")

    rows = run_jobs(drops_job, [(s, i) for s in (7, 10) for i in held_out(40)], "exp14_drops")
    for s in (7, 10):
        missed = [(np.array(r["held"][b][g]), r["near"][g], r["every"]) for r in rows if r["side"] == s for b in (0, 1) for g in (0, 1) if not r["in_plan"][b][g]]
        once = [(np.nonzero(h)[0][-1] + 1) * e for h, _, e in missed if h.any()]
        back = sum((np.diff(h[h.argmax():].astype(int)) == 1).any() for h, _, _ in missed if h.any())
        print(f"{s}x{s}, messages: {len(missed)} missed goals in 80 trials, {sum(n for _, n, _ in missed)} of them the goal nearer to the start; "
              f"{len(once)} were held before, last at iteration {np.percentile(once, [0, 50, 100]) if once else ''}; {back} taken back in between")
