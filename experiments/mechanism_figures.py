"""Figures of the two goal-plan mechanisms (experiment 14, needs matplotlib and the rows of exp14_mechanism).

Run: python -m experiments.mechanism_figures [folder]     (default: results/figures; about a minute)"""
import json
import sys
from pathlib import Path

from .common import RESULTS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gpcore import PRESETS, GoalPlanModel, readouts as ro
from gpcore.dataset import load
from gpcore.draw import GOAL, draw_world, legend_handles

from .exp11_subsets import world
from .exp12_breaks import SIDES, held_out
from .exp14_mechanism import NAMES, TIMES, corridor, inside

COLOR = dict(activity="#b3261e", messages="#1f5fa8")
CORRIDOR = corridor(8, 8, 3, (1, 6))                          # 2 steps to the near reward, 5 back to the far one: just enough


def settle(w, name, seed=0, batch=1, times=(1200,)):
    """The model, and what is `inside` it after each number of iterations."""
    m, trace = GoalPlanModel(w, PRESETS[name], batch=batch, seed=seed), []
    for before, now in zip((0,) + tuple(times), times):
        m.relax(now - before)
        trace.append(inside(m))
    return m, trace


def slot_place(ax, x, path, goals, title):
    """Rates (K, L) of a corridor as a picture, slots from left to right; circles = the plan, orange = reward places."""
    ax.imshow(x.T, cmap="Greys", vmin=0, vmax=1, origin="lower", aspect="equal")
    ax.plot(path, "o", mfc="none", mec=COLOR["messages"], ms=11, mew=1.3)
    for g in goals:
        ax.axhline(g - 0.5, color=GOAL, lw=0.8)
        ax.axhline(g + 0.5, color=GOAL, lw=0.8)
    for k, i in zip(*np.nonzero(x > 0.05)):
        ax.text(k, i, f"{x[k, i]:.1f}".lstrip("0") if x[k, i] < 0.95 else "1", ha="center", va="center", fontsize=6.5,
                color="w" if x[k, i] > 0.5 else "k")
    ax.set(xticks=range(x.shape[0]), yticks=range(x.shape[1]), title=title)


def corridor_inside(path):
    """All quantities of the settled state, slot by place, under both mechanisms."""
    fig, axes = plt.subplots(2, 5, figsize=(14.5, 6.6), layout="constrained", sharex=True, sharey=True)
    titles = dict(F="F: from the slot before", B="B: from the slot after", m="m: F x B, normalised", a="a: share of the drive", r="r: activity")
    for row, name in zip(axes, NAMES):
        m, (q,) = settle(CORRIDOR, name)
        for ax, k in zip(row, titles):
            slot_place(ax, q[k][0], ro.path(m.r)[0], CORRIDOR.desired_places, titles[k] if name == "activity" else "")
        row[0].set_ylabel(f"{name}\nplace in the corridor", fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("slot (steps ahead)")
    fig.savefig(path, dpi=140)


def corridor_time(path, last=400):
    """Who gets the drive of each reward, and which slot is active there, during the first iterations."""
    times = tuple(range(5, last + 1, 5))
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6), layout="constrained", sharex=True, sharey=True)
    for row, name in zip(axes, NAMES):
        _, trace = settle(CORRIDOR, name, times=times)
        for j, (g, what) in enumerate((("near", 1), ("far", 6))):
            for ax, key, label in ((row[2 * j], "a", "share a"), (row[2 * j + 1], "r", "activity r")):
                x = np.array([q[key][0, :, what] for q in trace])
                image = ax.imshow(x.T, cmap="Greys", vmin=0, vmax=1, origin="lower", aspect="auto", extent=(0, last, -0.5, 7.5))
                ax.axhline({"near": 2, "far": 7}[g], color=GOAL, lw=1, ls="--")
                if name == "activity":
                    ax.set_title(f"{g} reward (place {what}): {label}", fontsize=10)
        row[0].set_ylabel(f"{name}\nslot", fontsize=11)
        row[0].set_yticks(range(8))
    for ax in axes[1]:
        ax.set_xlabel("iteration")
    fig.colorbar(image, ax=axes, shrink=0.6)
    fig.savefig(path, dpi=140)


def maze_time(path, side=7, times=(25, 50, 100, 200, 1200)):
    """The plan during the relaxation in the first test maze where "activity" ends broken and "messages" does not."""
    for i in held_out(60):
        w = world(side, i, 1 / 2, None)
        runs = {n: settle(w, n, seed=i, batch=2, times=times)[1] for n in NAMES}
        broken = {n: ro.path_validity(runs[n][-1]["r"], w.adjacency())[0] < 1 for n in NAMES}
        if broken["activity"] and not broken["messages"]:
            break
    fig, axes = plt.subplots(2, len(times), figsize=(15, 6.5))
    fig.subplots_adjust(left=0.03, right=0.995, top=0.93, bottom=0.07, wspace=0.06, hspace=0.08)
    for row, n in zip(axes, NAMES):
        for ax, t, q in zip(row, times, runs[n]):
            draw_world(ax, w, plan=q["r"][0])
            if n == "activity":
                ax.set_title(f"iteration {t}", fontsize=11)
        row[0].set_ylabel(n, fontsize=12)
    fig.legend(handles=legend_handles(), ncols=3, loc="lower center", frameon=False)
    fig.savefig(path, dpi=130)
    print(f"maze_time: {side}x{side}, maze {i}")


def claims_summary(path):
    """Trials with claims that cannot be connected, and what became of those present at iteration 100."""
    rows = [json.loads(line) for line in (RESULTS / "exp14_claims.jsonl").read_text().splitlines()]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", width_ratios=(3, 2))
    for n in NAMES:
        for x, (s, style, marker) in enumerate(zip(SIDES, (":", "--", "-"), "osD")):
            g = [r for r in rows if (r["side"], r["name"]) == (s, n)]
            left.plot(TIMES, np.mean([r["misfit"] for r in g], (0, 2)), color=COLOR[n], ls=style, marker=marker, ms=5, label=f"{n}, {s}x{s}")
            pairs, kept = (np.sum([r[k] for r in g], (0, 2))[TIMES.index(100)] for k in ("pairs", "kept"))
            at = x + 0.2 * (1 if n == "messages" else -1)
            right.bar(at, kept / pairs, 0.36, color=COLOR[n])
            right.text(at, kept / pairs + 0.02, f"{kept}/{pairs}", ha="center", fontsize=9)
    left.set(xscale="log", xticks=TIMES, xticklabels=TIMES, xlabel="iteration", ylim=(-0.03, 1.03), ylabel="fraction of trials",
             title="Two rewards are held that no path can connect")
    left.minorticks_off()
    fig.legend(*left.get_legend_handles_labels(), loc="outside lower left", frameon=False, fontsize=9, ncols=6)
    right.set(xticks=range(3), xticklabels=[f"{s}x{s}" for s in SIDES], ylim=(0, 1), title="Such pairs at iteration 100: still held at the end")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=140)


def failures(path):
    """Three ways in which "messages" fails; the cases are named in the write-up."""
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.3))
    fig.subplots_adjust(left=0.01, right=0.995, top=0.82, bottom=0.12, wspace=0.08)
    small, big, back = world(5, 126, 1 / 3, None), load(10)[136], world(10, 120, 1 / 2, None)
    m, _ = settle(small, "messages", seed=126, batch=2)
    draw_world(axes[0], small, plan=m.r[0])
    axes[0].set_title("1a. undecided: the most active\nplace of each slot", fontsize=10)
    draw_world(axes[1], small, heat=np.clip(m.r[0, 1:].sum(0), 0, 1))
    axes[1].set_title("1b. same state: activity\nsummed over slots 1 to 5", fontsize=10)
    _, (early, late) = settle(big, "messages", seed=136, batch=2, times=(25, 1200))
    for ax, q, t in ((axes[2], early, 25), (axes[3], late, 1200)):
        draw_world(ax, big, plan=q["r"][0])
        ax.set_title(f"2. near goal given up, not taken back\niteration {t}", fontsize=10)
    m, _ = settle(back, "messages", seed=120, batch=2)
    draw_world(axes[4], back, plan=m.r[0])
    axes[4].set_title("3. back and forth beside one reward", fontsize=10)
    fig.legend(handles=legend_handles(), ncols=3, loc="lower center", frameon=False)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    corridor_inside(out / "mechanism_inside.png")
    corridor_time(out / "mechanism_time.png")
    maze_time(out / "mechanism_maze.png")
    claims_summary(out / "mechanism_claims.png")
    failures(out / "mechanism_failures.png")
