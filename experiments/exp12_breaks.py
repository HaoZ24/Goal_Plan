"""Experiment 12: why does a long plan break, and does another competition between slots prevent it?

why:   when does the plan settle, and how many steps are missing between the rewards on both sides of the first jump?
       With the final goal input held fixed, the best legal path is found exactly (Viterbi). What it collects beyond
       the plan is lost in the messages; what it lacks to the best subset is lost because the wrong slots won.
fix:   the scattered task with slots for half of the full tour. "both" is PRESETS["M3"]: slots compete by the messages
       from their neighbours, not by their own activity, and forward and backward messages are kept apart.
walks: the scattered task (rewards are used up), and the two-goal task of the dataset.
The parameters were chosen on the first ten mazes of each route length band. Here only other mazes are used.
Run: python -m experiments.exp12_breaks     (about an hour)
"""
from .common import mean_sem, run_jobs
from collections import Counter

import numpy as np

from gpcore import PRESETS, Config, GoalPlanModel, readouts as ro, sim
from gpcore.dataset import load
from gpcore.model import attention_share
from gpcore.world import all_distances

from .exp11_subsets import judge, policies, world

NEW = PRESETS["M3"]
MODELS = {"standard": Config(), "standard, 0.02 / N": Config(inhibition=NEW.inhibition),
          "by messages only": NEW.with_(split_messages=False, inhibition=0.25),
          "split only": Config(split_messages=True, inhibition=NEW.inhibition), "both": NEW}
SIDES, TIMES = (5, 7, 10), (50, 100, 200, 400, 800, 1200)
held_out = lambda n: [half + i for half in (0, 100) for i in range(20, 20 + n // 2)]            # maze numbers


def best_path(score, A, start):
    """The legal path that always moves and has the highest summed score (K, N), by dynamic programming."""
    step = np.where((A > 0) & ~np.eye(len(A), dtype=bool), 0.0, -np.inf)
    total, came_from = np.where(np.arange(len(A)) == start, 0.0, -np.inf), []
    for k in range(1, len(score)):
        options = total + step                               # [i, j]: at j in slot k - 1, then at i in slot k
        came_from.append(options.argmax(1))
        total = options.max(1) + score[k]
    path = [int(total.argmax())]
    for previous in reversed(came_from):
        path.append(int(previous[path[-1]]))
    return np.array(path[::-1])


def why_job(side, i):
    """The standard model in one maze: its plan during the relaxation, and the best path under its final goal input."""
    w = world(side, i, 1 / 2, None)
    A, D, goals = w.adjacency(), all_distances(w.adjacency()), w.desired_places
    _, _, worth = policies(side, i, 1 / 2, None)
    m, plans = GoalPlanModel(w, MODELS["standard"], batch=2, seed=i), []
    for before, now in zip((0,) + TIMES, TIMES):
        m.relax(iters=now - before)
        plans.append(ro.path(m.r))
    score = attention_share(m.z, m.zG, m.cfg.attention_form, m.cfg.attention_beta, m.cfg.attention_eps) + m.zG[:, None]
    out = dict(broken=[], settled=[], missing=[], worth=[], best_worth=[])
    for b, plan in enumerate(plans[-1]):
        jumps = np.nonzero(A[plan[:-1], plan[1:]] == 0)[0]
        until = jumps[0] + 1 if len(jumps) else w.K
        stops = [k for k in range(w.K) if k == 0 or plan[k] in goals]                            # start and rewards
        after = [k for k in stops if k >= until]
        k0, k1 = (max(k for k in stops if k < until), after[0]) if after else (0, 0)
        out["broken"].append(len(jumps) > 0)
        out["settled"].append([(p[b] == plan).mean() for p in plans])                           # per entry of TIMES
        out["missing"].append(int(D[plan[k0], plan[k1]] - (k1 - k0)) if after else None)
        out["worth"].append(worth(frozenset(plan[:until].tolist()) & set(goals)))
        out["best_worth"].append(worth(frozenset(best_path(score[b], A, w.start).tolist()) & set(goals)))
    return dict(side=side, i=i, **out)


def job(side, i, share, model, walk):
    """The scattered task as in experiment 11: first plan, and if `walk` T replanned steps."""
    w = world(side, i, share, None)
    out = sim.execute(w, w.K - 1 if walk else 0, MODELS[model], batch=2, seed=i, collect=True)
    return dict(side=side, i=i, share=share, value=None, model=model, walk=walk, plan=ro.path(out["rP"][0]), locs=out["locs"].T)


def two_goal_job(side, i, model):
    """The two-goal task of the dataset: first plan, and a walk of at most 2K steps."""
    w = load(side)[i]
    out = sim.execute(w, 2 * w.K, MODELS[model], batch=2, seed=i, stop_when_done=True)
    plan, A, goals = out["rP"][0], w.adjacency(), w.desired_places
    return dict(side=side, i=i, model=model, long=i >= 100, planned=ro.route_planned(plan, A, w.start, goals),
                broken=ro.path_validity(plan, A) < 1, claimed=ro.all_claimed(plan, goals), reached=ro.all_reached(out["locs"], goals))


def table(rows, columns, base="standard"):
    """One line per size, share and model: means, and for every other model the paired difference of `worth`."""
    print(f"{'':34s}" + "".join(f"{c:>16s}" for c in columns) + f"{'gain in ' + columns[-1]:>28s}")
    for key in dict.fromkeys((r["side"], r["share"], r["model"]) for r in rows):
        of = {m: {r["i"]: r for r in rows if (r["side"], r["share"], r["model"]) == (*key[:2], m)} for m in (base, key[2])}
        gain = [np.mean(of[key[2]][i][columns[-1]]) - np.mean(of[base][i][columns[-1]]) for i in of[key[2]]]
        draws = np.random.default_rng(0).choice(gain, size=(2000, len(gain))).mean(1)
        print(f"{f'{key[0]}x{key[0]}, {key[1]:.2f}, {key[2]}':34s}" + "".join(f"{mean_sem(list(of[key[2]].values()), c):>16s}" for c in columns)
              + ("" if key[2] == base else f"   {np.mean(gain):+.2f} [{np.percentile(draws, 2.5):+.2f}, {np.percentile(draws, 97.5):+.2f}]"))


if __name__ == "__main__":
    why = run_jobs(why_job, [(s, i) for s in SIDES for i in held_out(60)], "exp12_why")
    print("standard model, broken plans only: value before the break / best possible value, the same for the best legal path under\n"
          f"the same goal input, and the share of slots that already plan their final place after {TIMES} iterations")
    for s in SIDES:
        t = [{k: r[k][b] for k in ("settled", "missing", "worth", "best_worth")} for r in why if r["side"] == s for b in (0, 1) if r["broken"][b]]
        missing = Counter(x["missing"] for x in t)
        print(f"{s}x{s}: {len(t)} broken, value {np.mean([x['worth'] for x in t]):.2f}, best path {np.mean([x['best_worth'] for x in t]):.2f}, settled "
              f"{np.mean([x['settled'] for x in t], 0).round(2).tolist()}\n      steps missing at the first jump: {dict(sorted((k, n) for k, n in missing.items() if k is not None))}, no reward after it: {missing[None]}")

    jobs = [(s, i, 1 / 2, m, False) for s in SIDES for m in MODELS for i in held_out(60)]
    jobs += [(s, i, share, m, False) for share in (1 / 3, 2 / 3) for s in SIDES for m in ("standard", "both") for i in held_out(60)]
    jobs += [(13, i, 1 / 2, m, False) for m in ("standard", "both") for i in held_out(20)]
    walks = [(s, i, 1 / 2, m, True) for s in SIDES for m in ("standard", "both") for i in held_out(40)]
    rows = [judge(r) for r in run_jobs(job, jobs + walks, "exp12_breaks")]
    for r in rows:
        r["broken"] = [not x for x in r["legal"]]
    print("\nfirst plans, scattered task: mean+-sem over mazes, gain with 95% interval over the same mazes")
    table([r for r in rows if not r["walk"]], ("T", "n_best", "broken", "listed", "taken", "visits", "worth"))
    print("\nlegal plans, half of the tour: value / best value, and nearest-first in the same trials")
    for s in SIDES:
        for m in MODELS:
            group = [r for r in rows if (r["side"], r["share"], r["model"], r["walk"]) == (s, 1 / 2, m, False)]
            pairs = [(np.mean(np.array(r["worth"])[r["legal"]]), r["p_nearest"]) for r in group if any(r["legal"])]
            print(f"{f'{s}x{s}, {m}':34s}" + "".join(f"{x:8.2f}" for x in np.mean(pairs, 0)) + f"  ({len(pairs)} mazes)")
    print("\nwalks of T steps, scattered task")
    table([r for r in rows if r["walk"]], ("n_best", "worth", "walked", "walk_worth"))

    two = run_jobs(two_goal_job, [(s, i, m) for s in (7, 10) for m in ("standard", "both") for i in held_out(40)], "exp12_two_goals")
    print("\ntwo-goal task")
    for r in two:
        r["share"] = 1.0
    for name, group in (("7-9 steps", [r for r in two if not r["long"]]), ("10-13 steps", [r for r in two if r["long"]])):
        print(name)
        table(group, ("broken", "claimed", "planned", "reached"))
