"""Experiment 16: how large may the parameters of the attention step be?   Theory first, then phase diagrams.

The attention step of exp15 gives slot k the drive   V_i + c log a[k,i]   for goal i, with a = softmax_k(beta log m[k,i]).
  V  goal strength in nats (drive_gain * value);   c  price of dividing a goal;   beta  sharpness.
Theory. n slots that divide a place equally have a = 1/n, so each gets V - c log n. This is the slope (up to a constant that is
the same for all places) of
    F = sum over places of  n_i V_i - c n_i log n_i ,                                                               (1)
so a settled plan should be the legal path with the largest F: slots are a limited resource, divided among places. (1) has
no free number, and multiplying V and c by the same factor changes nothing: only c / V counts. `corridor` compares the best
path of (1), found by trying all paths, with the model.
While the plan forms the shares are not equal. A slot whose similarity m is lower than the best slot's has
log a = beta (log m - log m_best) and still gets a positive drive only if
    log m_best - log m  <  V / (beta c) .                                                                          (2)
So V / (beta c) is how much worse, in nats, a slot may fit and still stay a candidate, and beta c / V should be what counts.
`tuning` is the phase diagram on the 20 tuning mazes; `test` uses new values of beta and V on held-out mazes. The prediction,
fixed before that run: the best beta c / V is 0.5 again, for both.
Result: it is, up to the coarse grid. The value 0.5 itself is measured, not derived, and drifts a little with V (3 to 12).
The preset "messages" (beta 3, c 1, V about 6) already sits there, so this explains its numbers and does not improve them.
Limit (exp17): outside V = 3 to 12 the right ratio alone does not give good plans; V has a range of its own.
Set by hand here: the form of the attention step; V is the mean over goals (values 0.4 to 0.8, mean 0.6).
Run: python -m experiments.exp16_phase      (about 15 minutes; the figure needs matplotlib)
"""
from .common import RESULTS, run_jobs

import numpy as np

from gpcore.world import Goal

from .exp12_breaks import held_out
from .exp13_directions import TUNING, interval
from .exp14_mechanism import corridor
from .exp15_attention import VARIANTS, Attention, plan_job

MEAN_VALUE = 0.6
TASKS = [("scattered", 7), ("scattered", 10), ("two goals", 7), ("two goals", 10)]
SMALLER, PRICES, LENGTHS = (0.5, 1.0, 2.0, 3.0, 4.0), (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0), (9, 11, 13, 15)
RATIOS = (0.03, 0.06, 0.1, 0.17, 0.25, 0.35, 0.5, 0.7, 1.0)                                   # c / V
SETTINGS = [(b, 10.0) for b in (1.0, 2.0, 3.0, 6.0)] + [(3.0, 5.0), (3.0, 20.0)]               # beta, drive_gain
NEW, PRODUCTS = [(1.5, 15.0), (4.5, 7.0)], (0.125, 0.25, 0.5, 1.0, 2.0)                        # for the test: beta c / V


def variant(beta, gain, ratio):
    """Name of the attention step with these numbers, entered in the table that `plan_job` reads."""
    name = f"beta {beta}, gain {gain}, c/V {ratio:.4f}"
    VARIANTS[name] = dict(beta=beta, cost=ratio * gain * MEAN_VALUE, config=dict(drive_gain=gain))
    return name


GRID = {variant(b, g, x): (b, g, x) for b, g in SETTINGS for x in RATIOS}
TEST = {variant(b, g, p / b): (b, g, p) for b, g in NEW for p in PRODUCTS}


def corridor_job(K, difference, c, beta, start=4, near=6, far=10, length=13):
    """A goal of 6 nats and, behind it, a smaller one. Is the smaller one held, by the model and by the best path of (1)?"""
    V = np.zeros(length)
    V[near], V[far] = 6.0, 6.0 - difference
    paths = np.full((1, 1), start, np.int8)
    for _ in range(K - 1):                                     # every path; standing still earns no support in the model
        paths = np.concatenate([np.concatenate([paths, paths[:, -1:] + np.int8(d)], 1) for d in (-1, 1)])
        paths = paths[(paths[:, -1] >= 0) & (paths[:, -1] < length)]
    n = np.stack([(paths == i).sum(1) for i in range(length)], 1)
    F = (n * V - c * n * np.log(np.maximum(n, 1))).sum(1)
    w = corridor(length, K, start, (near, far))
    w.goals[1] = Goal(far, V[far] / 10)
    VARIANTS["corridor"] = dict(beta=beta, cost=c)
    m = Attention(w, VARIANTS["corridor"], batch=6)
    m.relax()
    return dict(K=K, difference=difference, c=c, beta=beta, theory=bool(n[F.argmax(), far] > 0), model=m.r[:, :, far].sum(1) > 0.5)


def fit(x, y, degree=4):
    """R2 and the maximum of a smooth curve through y(log x)."""
    p, grid = np.polyfit(np.log(x), y, degree), np.linspace(np.log(min(x)), np.log(max(x)), 400)
    return 1 - ((y - np.polyval(p, np.log(x))) ** 2).sum() / ((y - y.mean()) ** 2).sum(), np.exp(grid[np.polyval(p, grid).argmax()])


def mean(rows, name, task, key="worth"):
    return np.nanmean([r[key] for r in rows if (r["name"], r["task"], r["side"]) == (name, *task)])


def figure(line, grid, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams |= {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    ax = axes[0]                                               # smallest c that keeps the smaller goal
    least = lambda K, d, held: min((r["c"] for r in line if (r["K"], r["difference"]) == (K, d) and held(r)), default=np.nan)
    for K, color in zip(LENGTHS[::3], ("tab:blue", "tab:orange")):
        ax.plot(SMALLER, [least(K, d, lambda r: r["theory"]) for d in SMALLER], "k-" if K == LENGTHS[0] else "k--", label=f"formula, {K} slots")
        for b, marker in ((1.0, "o"), (3.0, "^")):
            ax.plot(SMALLER, [least(K, d, lambda r: r["beta"] == b and np.mean(r["model"]) > 0.5) for d in SMALLER], marker, color=color, label=f"model, {K} slots, β = {b:.0f}")
    ax.set(xlabel="how much weaker the second goal is (nats)", ylabel="smallest c that keeps it", ylim=(0, 3.4), title="Corridor: formula without free numbers")
    ax.legend(frameon=False, fontsize=7, ncols=2, loc="upper left")
    score = lambda n: np.mean([mean(grid, n, t) for t in TASKS])
    for ax, power, label in ((axes[1], 0, "c / V"), (axes[2], 1, "β c / V")):
        for (b, g), marker in zip(SETTINGS, "osD^vP"):
            ax.plot([x * b ** power for x in RATIOS], [score(variant(b, g, x)) for x in RATIOS], marker + "-", ms=4, lw=1, label=f"β = {b:.0f}, V = {g * MEAN_VALUE:.0f}")
        ax.set(xscale="log", xlabel=label, ylim=(0.2, 0.8), title="Tuning mazes against " + label)
    for (b, g), marker in zip(NEW, "*X"):
        axes[2].plot(PRODUCTS, [np.mean([mean(test, variant(b, g, p / b), t) for t in TASKS]) for p in PRODUCTS], "k" + marker, ms=8, label=f"held-out mazes: β = {b}, V = {g * MEAN_VALUE:.1f}")
    axes[1].set_ylabel("plan quality (mean of 4 tasks)")
    axes[2].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(RESULTS / "exp16_phase.png", dpi=200)


if __name__ == "__main__":
    line = run_jobs(corridor_job, [(K, d, c, b) for K in LENGTHS for d in SMALLER for c in PRICES for b in (1.0, 3.0)], "exp16_corridor")
    for b in (1.0, 3.0):
        x = [((np.mean(r["model"]) > 0.5), r["theory"]) for r in line if r["beta"] == b]
        print(f"corridor, beta {b}: the formula is right in {np.mean([m == t for m, t in x]):.3f} of {len(x)} settings;"
              f" kept by the model only {sum(m and not t for m, t in x)}, by the formula only {sum(t and not m for m, t in x)}")

    grid = run_jobs(plan_job, [(*t, i, n) for t in TASKS for n in GRID for i in TUNING], "exp16_tuning")
    for t in TASKS:
        print("\n" + "%s, %dx%d" % (*t, t[1]) + ": value (broken), columns c / V = " + str(RATIOS))
        for b, g in SETTINGS:
            print(f"  beta {b}, V {g * MEAN_VALUE:4.0f}: " + " ".join(f"{mean(grid, variant(b, g, x), t):.2f} ({mean(grid, variant(b, g, x), t, 'broken'):.2f})" for x in RATIOS))
        y = np.array([mean(grid, n, t) for n in GRID])
        for label, x in (("c / V", [x for b, g, x in GRID.values()]), ("beta c / V", [b * x for b, g, x in GRID.values()])):
            print(f"  one curve in {label}: R2 %.2f, best at %.2f" % fit(x, y))

    test = run_jobs(plan_job, [(*t, i, n) for t in TASKS for n in TEST for i in held_out(60)], "exp16_test")
    print("\nheld-out mazes, value (broken), columns beta c / V =", PRODUCTS)
    for b, g in NEW:
        for t in TASKS:
            of = [{r["i"]: np.mean(r["worth"]) for r in test if (r["name"], r["task"], r["side"]) == (variant(b, g, p / b), *t)} for p in PRODUCTS]
            print(f"  beta {b}, V {g * MEAN_VALUE:.1f}, {t[0]}, {t[1]}: " + " ".join(f"{mean(test, variant(b, g, p / b), t):.2f} ({mean(test, variant(b, g, p / b), t, 'broken'):.2f})" for p in PRODUCTS)
                  + "; minus 0.5: " + ", ".join(interval([o[i] - of[2][i] for i in o]) for o in of))
    figure(line, grid, test)
