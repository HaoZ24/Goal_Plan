"""Experiment 13: should slots compete by the forward and the backward message together, or by each apart?

All models keep forward and backward messages in separate states (split_messages); only the share differs:
M: both messages together (PRESETS["M3"]). MF, MB: the forward or the backward message alone. MFB: one competition per
direction, and the two shares multiplied.
tune: every form with four sharpnesses on the mazes that exp12 used for tuning. Per form the best sharpness is kept, by
      the mean of five numbers: value / best value on scattered rewards (three sizes), legal plans to both goals (two sizes).
test: these four models and the standard one on the held-out mazes of exp12; walks with scattered rewards only for M and
      the best of the others.
Run: python -m experiments.exp13_directions     (about 40 minutes)
"""
from .common import mean_sem, run_jobs

import numpy as np

from gpcore import readouts as ro, sim
from gpcore.dataset import load

from .exp11_subsets import judge, world
from .exp12_breaks import MODELS, NEW, SIDES, held_out

FORMS, BETAS = ("M", "MF", "MB", "MFB"), (0.75, 1.5, 3.0, 6.0)
TUNING = [half + i for half in (0, 100) for i in range(10)]


def config(form, beta):
    return MODELS["standard"] if form == "standard" else NEW.with_(attention_form=form, attention_beta=beta)


def job(task, side, i, form, beta, walk):
    """First plan, and if `walk` the replanned steps, in one maze with scattered rewards or with two goals."""
    w = world(side, i, 1 / 2, None) if task == "scattered" else load(side)[i]
    steps = 0 if not walk else w.K - 1 if task == "scattered" else 2 * w.K
    out = sim.execute(w, steps, config(form, beta), batch=2, seed=i, **{"collect" if task == "scattered" else "stop_when_done": True})
    plan, A, goals = out["rP"][0], w.adjacency(), w.desired_places
    row = dict(task=task, side=side, i=i, share=1 / 2, value=None, form=form, beta=beta, walk=walk,
               plan=ro.path(plan), locs=out["locs"].T, broken=ro.path_validity(plan, A) < 1)
    if task == "two goals":
        row.update(worth=ro.route_planned(plan, A, w.start, goals), listed=ro.all_claimed(plan, goals), walked=ro.all_reached(out["locs"], goals))
    return row


def judged(rows):
    """Adds the readouts of experiment 11 to the scattered rows; `worth` of a two-goal row is a legal plan to both goals."""
    return [judge(r) if r["task"] == "scattered" else r for r in rows]


def interval(gain):
    """'mean [95% interval]' over mazes, by bootstrap."""
    low, high = np.percentile(np.random.default_rng(0).choice(gain, size=(5000, len(gain))).mean(1), [2.5, 97.5])
    return f"{np.mean(gain):+.2f} [{low:+.2f}, {high:+.2f}]"


def table(rows, columns, base):
    """One line per task, size and model: means, and the paired difference of broken plans and of the last column from `base`."""
    print(f"{'':32s}" + "".join(f"{c:>15s}" for c in columns) + f"{'broken - ' + base:>24s}{columns[-1] + ' - ' + base:>24s}")
    for task, side, form in dict.fromkeys((r["task"], r["side"], r["form"]) for r in rows):
        a, b = ({r["i"]: r for r in rows if (r["task"], r["side"], r["form"]) == (task, side, f)} for f in (form, base))
        gains = [interval([np.mean(a[i][c]) - np.mean(b[i][c]) for i in a]) for c in ("broken", columns[-1])]
        print(f"{f'{task}, {side}x{side}, {form}':32s}" + "".join(f"{mean_sem(list(a.values()), c):>15s}" for c in columns)
              + ("" if form == base else "".join(f"{g:>24s}" for g in gains)))


if __name__ == "__main__":
    places = [("scattered", s) for s in SIDES] + [("two goals", s) for s in (7, 10)]
    rows = judged(run_jobs(job, [(t, s, i, f, b, False) for f in FORMS for b in BETAS for t, s in places for i in TUNING], "exp13_tuning"))
    print("tuning mazes: broken / worth per task and size, and the mean worth\n" + " " * 12 + "".join(f"{f'{t}, {s}x{s}':>18s}" for t, s in places))
    best = {}
    for f in FORMS:
        for b in BETAS:
            groups = [[r for r in rows if (r["form"], r["beta"], r["task"], r["side"]) == (f, b, t, s)] for t, s in places]
            broken, worth = ([np.mean([np.mean(r[k]) for r in g]) for g in groups] for k in ("broken", "worth"))
            best[f] = max(best.get(f, (-1, 0)), (np.mean(worth), b))
            print(f"{f:4s}{b:4.1f}    " + "".join(f"{x:11.2f} / {y:.2f}" for x, y in zip(broken, worth)) + f"{np.mean(worth):9.3f}")
    print("kept:", {f: b for f, (_, b) in best.items()})

    models = [("standard", 0.0)] + [(f, b) for f, (_, b) in best.items()]
    plans = [("scattered", s, i, f, b, False) for s in SIDES for f, b in models for i in held_out(60)]
    rival = max((f for f in FORMS if f != "M"), key=best.get)
    walks = [("scattered", s, i, f, best[f][1], True) for s in SIDES for f in ("M", rival) for i in held_out(40)]    # slow
    two = [("two goals", s, i, f, b, True) for s in (7, 10) for f, b in models for i in held_out(40)]
    rows = judged(run_jobs(job, plans + two + walks, "exp13_test"))
    for name, group, columns in (("first plans", rows[:len(plans)], ("broken", "listed", "taken", "visits", "worth")),
                                 ("two goals: walks of at most 2K steps", rows[len(plans):len(plans) + len(two)], ("broken", "listed", "worth", "walked")),
                                 ("two goals: legal plans", rows[len(plans):len(plans) + len(two)], ("broken", "listed", "worth")),
                                 ("scattered rewards: walks of T steps", rows[len(plans) + len(two):], ("broken", "walk_worth"))):
        print(f"\nheld-out mazes, {name}")
        table(group, columns, "M")
