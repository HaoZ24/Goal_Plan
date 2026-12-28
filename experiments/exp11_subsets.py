"""Experiment 11: rewards all over the maze and too few slots for all of them. Which subset does the agent take?

The scattered task of the dataset: 4 to 6 rewards at least side / 2 steps apart, values 0.4 to 0.8, and a plan
of a third, half or two thirds of the shortest tour through all rewards. A subset can be collected in T = K - 1 steps
if its shortest tour is that short, so the best one is known. Two failures are kept apart: a plan that is no legal
path, and a legal plan with a poor subset. Policies with the same T, on the same mazes, for comparison:
    best      highest total value of all subsets that fit
    nearest   go to the nearest reward left, as long as it fits
    dearest   go to the most valuable reward that still fits
    random    go to a random reward that still fits (mean of 200 draws)
Walks replan after every step; a reward is used up when the agent stands on it.
Run: python -m experiments.exp11_subsets [mazes per size]     (about 1.5 hours with 60)
"""
from .common import mean_sem, n_arenas, run_jobs
from collections import Counter
from functools import lru_cache

import numpy as np

from gpcore import readouts as ro, sim
from gpcore.dataset import load
from gpcore.world import all_distances, spread, subset_costs

from .exp4_scenarios import BY_SIZE, config_of
from .exp8_dataset import pick

SIDES, SHARES = (5, 7, 10), (1 / 3, 1 / 2, 2 / 3)
RULES = {"0.25 / N": f"B15{BY_SIZE}0.25", "0.02": "B15", "nothing": f"B15{BY_SIZE}0"}         # weights lowered by


@lru_cache(maxsize=None)
def world(side, i, share, value):
    """Maze `i` of one size with its scattered rewards; value None = the stored values, which differ."""
    return load(side, "scattered", value=value, share=share)[i]


def job(side, i, share, value, condition, walk):
    """First plan, and if `walk` the places of T replanned steps. Two noise trials."""
    w = world(side, i, share, value)
    out = sim.execute(w, w.K - 1 if walk else 0, config_of(condition), batch=2, seed=i, collect=True)
    return dict(side=side, i=i, share=share, value=value, condition=condition, walk=walk,
                plan=ro.path(out["rP"][0]), locs=out["locs"].T)


@lru_cache(maxsize=None)
def policies(side, i, share, value):
    """What can be collected in T steps: {policy: (subset, its share of the best value)}, costs of all subsets."""
    w = world(side, i, share, value)
    D, T, costs = all_distances(w.adjacency()), w.K - 1, subset_costs(w)
    worth = {g.place: g.value for g in w.goals}
    total = lambda subset: sum(worth[g] for g in subset)
    best = max((s for s, steps in costs.items() if steps <= T), key=total)

    def greedy(score):
        """Go to the affordable reward with the highest score(here, reward), until none is left."""
        here, left, taken = w.start, T, set()
        while True:
            options = [g for g in worth if g not in taken and D[here, g] <= left]
            if not options:
                return frozenset(taken)
            g = max(options, key=lambda g: score(here, g))
            here, left = g, left - D[here, g]
            taken.add(g)

    rng = np.random.default_rng(i)
    chosen = {"best": best, "nearest": greedy(lambda here, g: -D[here, g]), "dearest": greedy(lambda here, g: worth[g])}
    share_of_best = lambda s: total(s) / total(best) if best else np.nan
    result = {name: (s, share_of_best(s)) for name, s in chosen.items()}
    result["random"] = None, np.mean([share_of_best(greedy(lambda here, g: rng.random())) for _ in range(200)])
    return result, costs, share_of_best


def judge(row):
    """Everything about one row that the tables need, one entry per trial."""
    side, i, share, value = (row[k] for k in ("side", "i", "share", "value"))
    w = world(side, i, share, value)
    A, D, goals = w.adjacency(), all_distances(w.adjacency()), set(w.desired_places)
    chosen, costs, share_of_best = policies(side, i, share, value)
    out = {k: [] for k in ("legal", "listed", "fits", "taken", "worth", "walked", "walk_worth", "box", "visits", "verdict", "subset", "is_best", "is_nearest", "is_dearest")}
    for plan, locs in zip(np.array(row["plan"]), np.array(row["locs"])):
        jumps = np.nonzero(A[plan[:-1], plan[1:]] == 0)[0]
        until = jumps[0] + 1 if len(jumps) else w.K                        # slots before the first illegal step
        listed, taken = frozenset(goals & set(plan.tolist())), frozenset(goals & set(plan[:until].tolist()))
        walked = frozenset(goals & set(locs.tolist()))
        verdict = ("broken" if len(jumps) else "best" if share_of_best(taken) > 1 - 1e-9 else
                   "too few" if len(taken) < len(chosen["best"][0]) else "wrong ones")
        values = dict(legal=not len(jumps), listed=len(listed), fits=costs[listed] <= w.K - 1, taken=len(taken),
                      worth=share_of_best(taken), walked=len(walked), walk_worth=share_of_best(walked),
                      box=spread(w, plan, D)["box"], verdict=verdict,
                      visits=np.isin(plan, list(goals)).sum() / max(len(listed), 1), subset=sorted(taken),
                      is_best=share_of_best(taken) > 1 - 1e-9, is_nearest=taken == chosen["nearest"][0], is_dearest=taken == chosen["dearest"][0])
        for k, v in values.items():
            out[k].append(v)
    return row | out | dict(T=w.K - 1, n_best=len(chosen["best"][0]), arena=f"{side}_{i}") | {
        f"p_{name}": s for name, (_, s) in chosen.items()}


def among(rows, key, keep="legal"):
    """'mean+-sem (trials)' of a readout over the trials in which `keep` holds, averaged within mazes first."""
    groups = [[v for v, ok in zip(np.broadcast_to(r[key], 2), r[keep]) if ok] for r in rows]
    groups = [{key: g} for g in groups if g]
    return f"{mean_sem(groups, key)} ({sum(len(g[key]) for g in groups)})" if len(groups) > 1 else "-"


def why_taken(rows, n_boot=2000):
    """Which rewards are in a legal plan? Regression over rewards that could be reached, on three properties.

    Returns {property: (slope, low, high)}: distance from the start in units of T, value, and steps to the nearest
    other reward in units of T. The interval resamples mazes."""
    X, y, maze = [], [], []
    for r in rows:
        w = world(r["side"], r["i"], r["share"], r["value"])
        D, T = all_distances(w.adjacency()), w.K - 1
        for ok, subset in zip(r["legal"], r["subset"]):
            for g in w.goals:
                if ok and D[w.start, g.place] <= T:
                    X.append((1.0, D[w.start, g.place] / T, g.value, min(D[g.place, h.place] for h in w.goals if h is not g) / T))
                    y.append(g.place in subset)
                    maze.append(r["arena"])
    X, y, names = np.array(X), np.array(y, float), sorted(set(maze))
    index = {m: np.nonzero(np.array(maze) == m)[0] for m in names}
    rng, fit = np.random.default_rng(0), lambda k: np.linalg.lstsq(X[k], y[k], rcond=None)[0]
    draws = [fit(np.concatenate([index[names[m]] for m in rng.integers(len(names), size=len(names))])) for _ in range(n_boot)]
    slope, (low, high) = fit(np.arange(len(y))), np.percentile(draws, [2.5, 97.5], axis=0)
    return {n: (slope[k], low[k], high[k]) for k, n in enumerate(("distance / T", "value", "isolation / T"), 1)}


if __name__ == "__main__":
    n = n_arenas(60)
    jobs = [(s, i, share, None, c, False) for c in RULES.values() for share in SHARES for s in SIDES for i in pick(n)]
    jobs += [(s, i, 1 / 2, 0.6, RULES["0.25 / N"], False) for s in SIDES for i in pick(n)]
    jobs += [(s, i, 1 / 2, None, RULES[rule], True) for rule in ("0.25 / N", "0.02") for s in SIDES for i in pick(n)]
    rows = [judge(r) for r in run_jobs(job, jobs, "exp11_subsets")]
    of = lambda **want: [r for r in rows if all(r[k] == v for k, v in want.items())]

    line = lambda label, cells: print(f"{label:28s}" + "".join(f"{c:>18s}" for c in cells))
    print(f"first plans, {n} mazes per size: mean+-sem over mazes. listed = rewards anywhere in the plan, fits = they could be "
          f"collected in T,\ntaken = rewards before the first illegal step, worth = their value / best possible value, box = share of the maze the plan spans,\nvisits = slots per reward in the plan")
    line("", ("T", "best subset size", "legal", "listed", "fits", "taken", "worth", "box", "visits"))
    for rule, condition in RULES.items():
        for share in SHARES:
            for s in SIDES:
                group = of(side=s, share=share, condition=condition, walk=False, value=None)
                line(f"{rule}, {share:.2f}, {s}x{s}", [mean_sem(group, k) for k in ("T", "n_best", "legal", "listed", "fits", "taken", "worth", "box", "visits")])
    for s in SIDES:
        line(f"equal values, 0.50, {s}x{s}", [mean_sem(of(side=s, value=0.6), k) for k in ("T", "n_best", "legal", "listed", "fits", "taken", "worth", "box", "visits")])

    print("\nwhat becomes of a first plan (trials): broken, or legal and best, with fewer rewards than the best subset, or as many but the wrong ones")
    for rule, condition in RULES.items():
        for share in SHARES:
            for s in SIDES:
                counts = Counter(v for r in of(side=s, share=share, condition=condition, walk=False, value=None) for v in r["verdict"])
                line(f"{rule}, {share:.2f}, {s}x{s}", [f"{k} {counts[k] / counts.total():.2f}" for k in ("broken", "best", "too few", "wrong ones")])

    print("\nlegal plans only: value / best value, and of the policies in the same trials (trials)")
    line("", ("plan", "nearest", "dearest", "random", "is best", "is nearest", "is dearest"))
    for rule, condition in RULES.items():
        for share in SHARES:
            for s in SIDES:
                group = of(side=s, share=share, condition=condition, walk=False, value=None)
                line(f"{rule}, {share:.2f}, {s}x{s}", [among(group, k) for k in ("worth", "p_nearest", "p_dearest", "p_random", "is_best", "is_nearest", "is_dearest")])
    print("\nlegal plans in which best, nearest and dearest are three different subsets")
    for rule, condition in RULES.items():
        hits = Counter()
        for r in of(condition=condition, walk=False, value=None):
            chosen, *_ = policies(r["side"], r["i"], r["share"], r["value"])
            if len({chosen[k][0] for k in ("best", "nearest", "dearest")}) == 3:
                for ok, *same in zip(r["legal"], r["is_best"], r["is_nearest"], r["is_dearest"]):
                    if ok:
                        hits[next((k for k, x in zip(("best", "nearest", "dearest"), same) if x), "another")] += 1
        print(f"{rule:12s}{dict(hits)}")
    print("\nwhich rewards are in a legal plan: slope [95% interval]")
    for rule, condition in RULES.items():
        for s in SIDES:
            group = of(side=s, condition=condition, walk=False, value=None)
            if sum(map(sum, (r["legal"] for r in group))) >= 20:
                print(f"{rule}, {s}x{s}: " + "  ".join(f"{k} {m:+.2f} [{a:+.2f}, {b:+.2f}]" for k, (m, a, b) in why_taken(group).items()))

    print("\nwalks of T steps, half of the full tour: rewards collected, value / best value, and the policies")
    line("", ("best subset size", "first plan taken", "collected", "worth, plan", "worth, walk", "nearest", "dearest", "random"))
    for rule in ("0.25 / N", "0.02"):
        for s in SIDES:
            line(f"{rule}, {s}x{s}", [mean_sem(of(side=s, condition=RULES[rule], walk=True), k) for k in
                                      ("n_best", "taken", "walked", "worth", "walk_worth", "p_nearest", "p_dearest", "p_random")])
