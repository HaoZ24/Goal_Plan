"""Experiment 18: can the slots know in time how far apart two goals are, and would it help?

Estimate. Every slot integrates with time constant tau, so news from n slots away has arrived to the fraction P(n + 1, t / tau)
(regularised gamma function), while a goal of V nats stands out from N places at t = -tau log(1 - log N / V). With V = 6, N = 100
that is t = 1.5 tau, when 2 to 6% of the news from 3 to 4 slots away has arrived. tau cancels: changing it cannot help.
fast:   messages and activity of a slot with their own, much shorter time constant, while the shares keep a slow one.
Upper bound, computed outside the model (`bound_job`): the similarity m is exact, taken from all legal walks at once.
  apart    every goal picks its most similar slot on its own: how often are two rewards of the best subset too close?
  in turn  one goal at a time, the most similar first; all others then compare anew, given the slots already taken. This
           order is imposed. The mechanism has none; the number only says what perfect and immediate information could give.
  sooner   the same with similarity  log m - k  for slot k. In the model: log m - `sooner` k, a hand-set preference.
Result: faster news makes plans worse, so its speed is not the obstacle. Goals that choose apart are too close in 0.68 to 0.87 of
pairs, even with exact similarities: m says where each goal fits, not where two goals fit together. Choosing in turn gives about
the value the model already has. (`fast` also stores the share as a state of its own, which alone lowers most values.)
Run: python -m experiments.exp18_information      (about 5 minutes)
"""
from .common import run_jobs
from itertools import combinations

import numpy as np

from gpcore.dataset import load
from gpcore.model import Z_MIN, logsumexp
from gpcore.world import all_distances

from . import exp15_attention as exp15
from .exp11_subsets import policies, world
from .exp12_breaks import held_out
from .exp13_directions import TUNING, interval
from .exp16_phase import TASKS


class Informed(exp15.Attention):
    """`fast` = (iterations per hop, time constant of the shares); `sooner` = nats of similarity lost per slot."""
    def __init__(self, world, options, batch=2, seed=0):
        options = dict(options)
        self.fast, self.sooner = options.pop("fast", None), options.pop("sooner", 0.0)
        super().__init__(world, options, batch, seed)
        self.slow = np.full((batch, self.K, self.N), -np.log(self.K))                    # log share, equal at first

    def share(self, inp, fwd, bwd):
        if not self.sooner:
            return super().share(inp, fwd, bwd)
        m = inp + fwd + bwd
        x = self.opt["beta"] * (m - logsumexp(m, -1) - self.sooner * np.arange(self.K)[:, None])
        return self.opt["cost"] * (x - logsumexp(x, -2))

    def _plan_step(self, inp, shift):
        if not self.fast:
            return super()._plan_step(inp, shift)
        (hop, tau), (fwd, bwd) = self.fast, self.messages()
        self.slow += (self.share(inp, fwd, bwd) - self.slow) / tau
        drive = inp + self.cfg.rec_noise * self.randn(self.r.shape) + self.slow + (self.log_wGP + self.zG)[:, None]

        def update(z, total):
            z = (1 - 1 / hop) * z + total / hop
            return np.clip(z - logsumexp(z, -1), Z_MIN, 0.0)

        self.zF, self.zB, self.z = update(self.zF, drive + fwd), update(self.zB, drive + bwd), update(self.z, drive + fwd + bwd)
        self.r = np.exp(self.z)


VARIANTS = {"messages": {}, **{f"fast {h:.0f}/{t:.0f}": dict(fast=(h, t)) for h, t in ((50.0, 50.0), (10.0, 50.0), (3.0, 50.0), (2.0, 200.0))},
            **{f"fast 2/200, beta {b:.0f}, c {c}": dict(fast=(2.0, 200.0), beta=b, cost=c) for b, c in ((1.0, 1), (1.0, 3), (1.0, 6), (1.0, 12), (3.0, 2), (3.0, 4), (6.0, 2))},
            **{f"sooner {s}": dict(sooner=s) for s in (0.01, 0.03, 0.1, 0.3, 1.0)}}
FINAL = ("messages", "fast 3/50", "sooner 0.03")


def plan_job(task, side, i, name):
    exp15.Attention, exp15.VARIANTS[name] = Informed, VARIANTS[name]
    return exp15.plan_job(task, side, i, name)


def similarity(A, K, start, taken):
    """Exact m (K, N): the share of all legal walks from `start` through the places `taken` {slot: place} that have slot k at i."""
    N, step, w = len(A), (A > 0) & ~np.eye(len(A), dtype=bool), np.ones((K, len(A)))
    for k, i in ({0: start} | taken).items():
        w[k] = np.arange(N) == i
    F, B = w.copy(), np.ones((K, N))
    for k in range(1, K):
        F[k] *= F[k - 1] @ step
        F[k] /= F[k].sum()
    for k in range(K - 2, -1, -1):
        B[k] = step @ (B[k + 1] * w[k + 1])
        B[k] /= B[k].sum()
    return F * B / (F * B).sum(1, keepdims=True)


def bound_job(task, side, i):
    w = world(side, i, 1 / 2, None) if task == "scattered" else load(side)[i]
    if task == "scattered":
        chosen, _, worth = policies(side, i, 1 / 2, None)
        best, nearest = chosen["best"][0], chosen["nearest"][1]
    else:
        best, nearest, worth = w.desired_places, np.nan, lambda taken: float(len(taken) == 2)
    A, D, goals, out = w.adjacency(), all_distances(w.adjacency()), w.desired_places, {}
    m = similarity(A, w.K, w.start, {})
    out["apart"] = [bool(abs(m[1:, a].argmax() - m[1:, b].argmax()) < D[a, b]) for a, b in combinations(best, 2)]
    for name, sooner in (("in turn", 0.0), ("sooner", 1.0)):
        taken = {}
        while True:
            m = similarity(A, w.K, w.start, taken)[1:]
            left = [g for g in goals if g not in taken.values() and m[:, g].max() > 1e-14]
            if not left:
                break
            score = {g: np.where(m[:, g] > 1e-14, np.log(np.maximum(m[:, g], 1e-300)) - sooner * np.arange(1, w.K), -np.inf) for g in left}
            g = max(left, key=lambda g: score[g].max())
            taken[int(score[g].argmax()) + 1] = g
        out[name] = worth(frozenset(taken.values()))
    return dict(task=task, side=side, i=i, nearest=nearest, **out)


if __name__ == "__main__":
    rows = run_jobs(bound_job, [(*t, i) for t in TASKS for i in held_out(60)], "exp18_bound")
    for t in TASKS:
        of = [r for r in rows if (r["task"], r["side"]) == t]
        pairs = [x for r in of for x in r["apart"]]
        print(f"{t[0]}, {t[1]}x{t[1]}, exact similarity: pairs too close when goals choose apart {np.mean(pairs):.2f} of {len(pairs)}; value when they choose in turn "
              f"{np.mean([r['in turn'] for r in of]):.2f}, sooner is more similar {np.mean([r['sooner'] for r in of]):.2f}; nearest first {np.mean([r['nearest'] for r in of]):.2f}")
    for label, names, mazes in (("tuning", VARIANTS, TUNING), ("held-out", FINAL, held_out(60))):
        print(f"\n{label} mazes, value (broken) slots per reward; columns {TASKS}")
        rows = run_jobs(plan_job, [(*t, i, n) for n in names for t in TASKS for i in mazes], f"exp18_{label}")
        of = {(n, t): [r for r in rows if r["name"] == n and (r["task"], r["side"]) == t] for n in names for t in TASKS}
        for n in names:
            print(f"  {n:24s}" + " | ".join("%.2f (%.2f) %.1f" % tuple(np.nanmean([r[k] for r in of[n, t]]) for k in ("worth", "broken", "slots")) for t in TASKS))
        for n in FINAL[1:] if label == "held-out" else ():
            print(f"  {n} - messages: " + ", ".join(interval([np.mean(a["worth"]) - np.mean(b["worth"]) for a, b in zip(of[n, t], of["messages", t])]) for t in TASKS))
