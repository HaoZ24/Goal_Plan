"""Experiment 15: a local search over the one attention step that puts goals into plan slots, as in slot attention.

Slot attention (Locatello et al. 2020), for input i and slot k:   attn = softmax_k( similarity(key_i, query_k) ),
and slot k is updated with the inputs, weighted by attn. Here an input is a goal: key = its place, value = its rate rG_i.
Every variant is the "messages" model with a change to one part of that step (`Attention`):
  query  "messages": where the neighbours expect the slot (m); "own": its own state r; a number q: r^(1-q) m^q
  key    0: the goal's place; g: a field around it, g^distance
  dot    similarity beta * <key, query> instead of beta * log <key, query>
  none   a goal may go to no slot: one more competitor with this similarity (before the log)
  eps    a floor added to the shares;    mean: the weighted mean of the paper (its Eq. 2)
  cost   the drive is log(a^cost rG): slots that divide a goal lose more
  linear the drive is linear * a * (goal log-rate above rest), so the total drive of a goal does not grow with its slots
  field  the value is a field around the goal, field^distance, instead of its place
BY_HAND takes away one hand-set part of the rest of the model at a time.
Outside that step, for comparison only: `unmet`, a goal loses this much drive (nats) per slot that holds it.
tune: the 20 tuning mazes, first plans.   test: held-out mazes, plans and walks.   retrace: two rewards on opposite sides
of the start, in a corridor (the way back must be repeated) and on a ring (it need not).
Run: python -m experiments.exp15_attention     (about 45 minutes)
"""
from .common import run_jobs

import numpy as np

from gpcore import PRESETS, GoalPlanModel, readouts as ro, sim
from gpcore.dataset import load
from gpcore.model import logsumexp
from gpcore.world import all_distances

from .exp11_subsets import policies, world
from .exp12_breaks import held_out
from .exp13_directions import TUNING, interval
from .exp14_mechanism import corridor, inside

TASKS = [("scattered", 5), ("scattered", 7), ("scattered", 10), ("two goals", 7), ("two goals", 10)]
VARIANTS = {
    "messages": {},
    # round 1: what is compared
    "own state, log, beta 1": dict(query="own", beta=1.0), "own state, log, beta 3": dict(query="own"),
    "own state, dot, beta 15": dict(query="own", dot=True, beta=15.0), "half own, half messages": dict(query=0.5),
    "messages, dot, beta 5": dict(dot=True, beta=5.0), "messages, dot, beta 15": dict(dot=True, beta=15.0),
    "key field 0.1": dict(key=0.1), "key field 0.3": dict(key=0.3),
    "no-slot 0.01": dict(none=0.01), "no-slot 0.1": dict(none=0.1), "floor 0.01": dict(eps=0.01), "weighted mean": dict(mean=True),
    # round 2: how much a slot gets
    "beta 1": dict(beta=1.0), "linear 1": dict(linear=1.0), "linear 3": dict(linear=3.0),
    **{f"beta {b:.0f}, cost {c}": dict(beta=b, cost=c) for b in (1.0, 3.0) for c in (2, 3, 4, 8)},
    # rounds 3 and 4: a goal is a field of places
    **{f"beta 1, cost 2, field {f}": dict(beta=1.0, cost=2, field=f) for f in (0.03, 0.2)},
    "beta 1, cost 3, field 0.2": dict(beta=1.0, cost=3, field=0.2), "beta 1, cost 2, key and field 0.2": dict(beta=1.0, cost=2, field=0.2, key=0.2),
    "field 0.03": dict(field=0.03),
    # outside the attention step
    "beta 1, unmet 2": dict(beta=1.0, unmet=2.0), "beta 1, cost 2, unmet 2": dict(beta=1.0, cost=2, unmet=2.0), "unmet 3": dict(unmet=3.0),
}
# parts of the model that are set by hand, each taken away from "messages"
BY_HAND = {
    "standing still allowed": dict(config=dict(fwd_self=None)), "weights not lowered": dict(config=dict(inhibition=0.0)),
    "weights lowered by 0.25 / N": dict(config=dict(inhibition=0.25)), "messages not split": dict(config=dict(split_messages=False)),
    "slots have no null option": dict(config=dict(null_plan=None)), "goals have no null option": dict(config=dict(null_goal=None)),
}
BY_HAND |= {f"messages at least {f:.0e}": dict(background=f) for f in (1e-3, 1e-5, 1e-8, 1e-12)}      # instead of 4e-44
VARIANTS |= BY_HAND
FINAL = ("messages", "beta 1, cost 2", "beta 1, cost 2, field 0.2", "beta 1, unmet 2")


class Attention(GoalPlanModel):
    """The "messages" model with another attention step; the options are explained at the top."""
    def __init__(self, world, options, batch=2, seed=0):
        self.opt = dict(query="messages", beta=3.0, key=0, dot=False, none=0, eps=0, mean=False, cost=1, linear=0, field=0, unmet=0, background=0, config={}) | options
        super().__init__(world, PRESETS["messages"].with_(**self.opt["config"]), batch, seed)
        D = all_distances(self.A).astype(float)
        D[D < 0] = np.inf
        self.fields = {g: g ** D for g in (self.opt["key"], self.opt["field"]) if g}

    def messages(self):
        fwd, bwd = super().messages()
        if self.opt["background"]:                             # an end slot has the message log 1 = 0, unchanged
            fwd, bwd = (np.maximum(x, np.log(self.opt["background"])) for x in (fwd, bwd))
        return fwd, bwd

    def share(self, inp, fwd, bwd):
        """log of (drive of place i on slot k / rG_i); the caller adds log rG_i."""
        o, zG, m = self.opt, self.zG[:, None], inp + fwd + bwd
        m = m - logsumexp(m, -1)
        w = {"messages": 1.0, "own": 0.0}.get(o["query"], o["query"])
        q = m if w == 1 else self.z if w == 0 else (1 - w) * self.z + w * m
        if 0 < w < 1:
            q = q - logsumexp(q, -1)
        if o["key"]:
            q = np.log(np.maximum(np.exp(q) @ self.fields[o["key"]], 1e-300))
        x = o["beta"] * (np.exp(q) if o["dot"] else q)
        total = logsumexp(x, -2)
        if o["none"]:
            total = np.logaddexp(total, o["beta"] * np.log(o["none"]))
        a = x - total
        if o["eps"]:
            a = np.logaddexp(a, np.log(o["eps"]))
        if o["mean"]:
            a = a - logsumexp(a, -1)
        a = o["cost"] * a
        if o["linear"]:
            return o["linear"] * np.exp(a) * (zG - zG.min(-1, keepdims=True)) - zG
        if o["field"]:
            return np.log(np.maximum(np.exp(a + zG) @ self.fields[o["field"]], 1e-300)) - zG
        return a

    def _goal_step(self):
        full = self.ext
        if self.opt["unmet"]:
            self.ext = np.maximum(full - self.opt["unmet"] * self.r.sum(-2), 0.0)
        super()._goal_step()
        self.ext = full


def plan_job(task, side, i, name, every=50):
    """First plan. Per trial: broken; value / best (scattered) or both goals planned; slots per reward; goals taken back."""
    w = world(side, i, 1 / 2, None) if task == "scattered" else load(side)[i]
    A, goals, m, held = w.adjacency(), w.desired_places, Attention(w, VARIANTS[name], seed=i), []
    for _ in range(m.cfg.iters // every):
        m.relax(every)
        held.append(m.r[:, :, goals].max(1) > 0.5)
    out = dict(broken=[], worth=[], slots=[], back=[])
    for b, p in enumerate(ro.path(m.r)):
        jumps = np.nonzero(A[p[:-1], p[1:]] == 0)[0]
        got = set(p[:jumps[0] + 1 if len(jumps) else w.K].tolist()) & set(goals)
        out["broken"].append(len(jumps) > 0)
        out["worth"].append(policies(side, i, 1 / 2, None)[2](frozenset(got)) if task == "scattered" else float(len(got) == 2 and not len(jumps)))
        out["slots"].append(np.mean([(p == g).sum() for g in goals if g in p] or [np.nan]))
        out["back"].append(int(((np.diff(np.array(held)[:, b].astype(int), axis=0) == 1).sum(0) > 1).sum()))
    a, m_ = (inside(m)[k][:, :, goals].max(1) for k in ("a", "m"))        # best slot per goal
    return dict(task=task, side=side, i=i, name=name, **out, taken=[[g in p for g in goals] for p in ro.path(m.r)], best_m=m_)


def walk_job(task, side, i, name):
    """Value / best that is collected (scattered), or both goals reached, when every step is planned anew."""
    w = world(side, i, 1 / 2, None) if task == "scattered" else load(side)[i]
    original, sim.GoalPlanModel = sim.GoalPlanModel, lambda world, cfg, batch, seed: Attention(world, VARIANTS[name], batch, seed)
    try:
        if task == "scattered":
            locs = sim.execute(w, w.K - 1, batch=2, seed=i, collect=True)["locs"]
            worth = [policies(side, i, 1 / 2, None)[2](frozenset(l.tolist()) & set(w.desired_places)) for l in locs.T]
        else:
            worth = ro.all_reached(sim.execute(w, 2 * w.K, batch=2, seed=i, stop_when_done=True)["locs"], w.desired_places)
    finally:
        sim.GoalPlanModel = original
    return dict(task=task, side=side, i=i, name=name, worth=worth)


def retrace_job(kind, near, far, extra, name):
    """Rewards `near` and near + far steps from the start, on opposite sides: legal plans with both."""
    K, there = 1 + 2 * near + far + extra, near + far
    w = corridor(14, K, near + 3, (3, there + 3)) if kind == "corridor" else corridor(2 * there, K, near, (0, there))
    if kind == "ring":
        A = w.adjacency()
        A[0, -1] = A[-1, 0] = 1
        w.adjacency = lambda: A
    m = Attention(w, VARIANTS[name], batch=16, seed=1)
    m.relax()
    return dict(kind=kind, name=name, planned=(ro.path_validity(m.r, w.adjacency()) == 1) & ro.all_claimed(m.r, w.desired_places))


def table(rows, keys):
    print(" " * 34 + "".join(f"{f'{t}, {s}x{s}':>21s}" for t, s in TASKS) + "   mean of the last")
    for n in dict.fromkeys(r["name"] for r in rows):
        cells = [[np.nanmean([r[k] for r in rows if (r["name"], r["task"], r["side"]) == (n, *t)]) for k in keys] for t in TASKS]
        print(f"{n:34s}" + "".join(f"{' '.join(f'{x:.2f}' for x in c):>21s}" for c in cells) + f"   {np.mean([c[-1] for c in cells]):.3f}", flush=True)


def gains(rows, key="worth", base="messages"):
    for t, s in TASKS:
        of = {n: {r["i"]: np.mean(r[key]) for r in rows if (r["name"], r["task"], r["side"]) == (n, t, s)} for n in FINAL}
        print(f"  {t}, {s}x{s}, {key} - {base}: " + "; ".join(f"{n}: {interval([v - of[base][i] for i, v in of[n].items()])}" for n in FINAL if n != base and of[n]))


if __name__ == "__main__":
    print("tuning mazes, first plans: broken, slots per reward, goals taken back per trial, value")
    table(run_jobs(plan_job, [(*t, i, n) for n in VARIANTS for t in TASKS for i in TUNING], "exp15_tuning"), ("broken", "slots", "back", "worth"))

    print("\nheld-out mazes (60 per task), first plans")
    rows = run_jobs(plan_job, [(*t, i, n) for n in FINAL for t in TASKS for i in held_out(60)], "exp15_test")
    table(rows, ("broken", "slots", "back", "worth"))
    gains(rows, "broken")
    gains(rows)
    pick = [(m, t) for r in rows if (r["name"], r["task"], r["side"]) == ("messages", "scattered", 10) for ms, ts in zip(r["best_m"], r["taken"]) for m, t in zip(ms, ts)]
    for taken in (True, False):
        x = [m for m, t in pick if t == taken]
        print(f"messages, 10x10, rewards {'in' if taken else 'not in'} the plan: {len(x)}, m of the best slot: quartiles {np.percentile(x, [25, 50, 75])}")

    print("\nrewards on opposite sides of the start: legal plans with both")
    jobs = [(k, *d, x, n) for n in FINAL for k in ("corridor", "ring") for d in ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)) for x in (0, 2)]
    rows = run_jobs(retrace_job, jobs, "exp15_retrace")
    for n in FINAL:
        print(f"{n:34s}" + "  ".join(f"{k} {np.mean([r['planned'] for r in rows if (r['name'], r['kind']) == (n, k)]):.2f}" for k in ("corridor", "ring")))

    print("\nheld-out mazes, walks (40 per task, 20 on scattered 10x10)")
    walked = [n for n in FINAL if "field" not in n]
    rows = run_jobs(walk_job, [(*t, i, n) for t in TASKS for n in walked for i in held_out(20 if t == ("scattered", 10) else 40)], "exp15_walks")
    table(rows, ("worth",))
    gains(rows)
