"""Figures of experiments 4 to 6, from the saved rows (needs matplotlib; run the experiments first).

Example arenas are never picked by hand: always the first ones of a cell, whatever happened in them.
Run: python -m experiments.figures [output folder]
"""
from .common import RESULTS
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gpcore import Config, readouts as ro, sim
from gpcore.draw import draw_world, legend_handles

from .exp5_value_scenarios import GAPS, outcome
from .scenarios import CELLS, SIDES, TOURS, arena

GOOD, BAD, GREY = "#1f5fa8", "#b3261e", "#6b6b6b"
MODELS = {"B15": "standard (B, beta 15)", "Ep5": "form E', beta 5", "weak": "half the goal drive",
          "short shift": "half the shift time",
          "self": "with forward self-support", "A": "no sharpening (A)", "clamped": "no goal layer"}


def load(name):
    """Rows of one experiment."""
    return [json.loads(line) for line in (RESULTS / f"{name}.jsonl").read_text().splitlines()]


def interval(values, n_boot=2000):
    """Mean of one number per arena and its 95% interval from resampling arenas."""
    values = np.asarray(values, float)
    draws = values[np.random.default_rng(0).integers(len(values), size=(n_boot, len(values)))].mean(1)
    return values.mean(), *np.percentile(draws, [2.5, 97.5])


def per_arena(rows, key, **match):
    """Trial mean of a readout in every row that has the given entries."""
    return [np.mean(r[key]) for r in rows if all(r[k] == v for k, v in match.items())]


def dots(ax, y, groups, color, marker="o", label=None):
    """Horizontal mean and interval per group, at heights y."""
    m, low, high = np.array([interval(g) for g in groups]).T
    ax.errorbar(m, y, xerr=[m - low, high - m], fmt=marker, color=color, ms=5, lw=1.2, label=label)


# -------------------------------------------------------------------- arenas
def gallery(rows, path):
    """The first plan in the first two arenas of every cell, and whether the walk then reached all goals."""
    of = {(r["cell"], r["seed"]): r for r in rows if r["condition"] == "B15"}
    fig, axes = plt.subplots(6, 7, figsize=(15, 15.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.04, wspace=0.08, hspace=0.24)
    for i, cell in enumerate(CELLS):
        for seed in (0, 1):
            ax, row = axes[2 * (i // 7) + seed, i % 7], of[cell, seed]
            draw_world(ax, arena(cell, seed), plan=row["plan"][0])
            planned, reached = row["planned"][0], row["reached"][0]
            ax.set_title((f"{cell}\n" if seed == 0 else "") + f"plan {'ok' if planned else 'broken'}, "
                         f"walk {'reached all' if reached else 'failed'}", fontsize=9,
                         color=GOOD if planned and reached else BAD if not reached else "black")
    fig.legend(handles=legend_handles(), ncols=3, loc="lower center", fontsize=10, frameon=False)
    fig.savefig(path, dpi=130)


def belt(cells, path, seed=0):
    """The plan after every second real step, in one arena of each given cell: does it only shift?"""
    height = 2.5 * len(cells)
    fig, axes = plt.subplots(len(cells), 6, figsize=(14, height))
    fig.subplots_adjust(left=0.03, right=0.99, top=1 - 0.35 / height, bottom=0.45 / height, wspace=0.06, hspace=0.12)
    for line, cell in zip(axes, cells):
        w = arena(cell, seed)
        out = sim.execute(w, 10, Config(), batch=2, seed=seed)                 # the noise of experiment 4
        for ax, t in zip(line, range(0, 11, 2)):
            draw_world(ax, w, plan=out["rP"][t, 0], walk=out["locs"][:t + 1, 0])
            missing = [g for g in w.desired_places if g not in out["locs"][:t + 1, 0]]
            ax.set_title(f"step {t}" + ("" if missing else ", all goals reached"), fontsize=9)
        line[0].set_ylabel(cell, fontsize=10)
    fig.legend(handles=legend_handles(walk=True), ncols=4, loc="lower center", fontsize=10, frameon=False)
    fig.savefig(path, dpi=130)


# -------------------------------------------------------------------- summaries
def success(rows, path):
    """Success of the standard model in every cell against chance, and of the other models."""
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(14, 6.2), width_ratios=(1.15, 0.8, 1.15), layout="constrained")
    y = -np.arange(len(CELLS))
    for key, color, marker, label in (("chance", GREY, "x", "random walk"), ("planned", "#d98a00", "s", "first plan is a legal route"),
                                      ("reached", GOOD, "o", "walk reached all goals")):
        shift = {"chance": 0, "planned": 0.16, "reached": -0.16}[key]
        dots(left, y + shift, [per_arena(rows, key, cell=c, condition="B15") for c in CELLS], color, marker, label)
    left.set(yticks=y, yticklabels=CELLS, xlim=(-0.03, 1.03), xlabel="fraction (mean over arenas, 95% interval)",
             title="Standard model in 21 kinds of environment")
    left.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.09), ncols=3, frameon=False, columnspacing=1)
    for side, color, marker in zip(SIDES, ("#7fb0dd", "#3b7fc4", "#123f73"), "os^"):
        m, low, high = np.array([interval(per_arena(rows, "reached", cell=f"side {side}, route {a}-{b}", condition="B15"))
                                 for a, b in TOURS]).T
        mid.errorbar(np.arange(3) + 0.06 * (side - 7) / 2, m, yerr=[m - low, high - m], color=color, marker=marker,
                     label=f"{side}x{side}")
    mid.set(xticks=range(3), xticklabels=[f"{a}-{b}" for a, b in TOURS], ylim=(0, 1.03), xlabel="route length (steps)",
            ylabel="walk reached all goals", title="Route length or maze size?")
    mid.legend(title="maze", frameon=False, loc="lower left")
    n_shared = len(per_arena(rows, "reached", cell="1 goal", condition="A"))
    table = np.array([[np.mean(per_arena([r for r in rows if r["seed"] < n_shared], "reached", cell=c, condition=m))
                       for m in MODELS] for c in CELLS])
    right.imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(table):
        right.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="w" if v > 0.6 else "k")
    right.set(yticks=range(len(CELLS)), yticklabels=[], title=f"Reached all goals, by model ({n_shared} shared arenas)")
    right.set_xticks(range(len(MODELS)), MODELS.values(), rotation=30, ha="right", fontsize=9)
    for ax in (left, mid):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is left else "y", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=150)


def choice(rows, path):
    """Order of the goals in a long plan, and the goal chosen by a short one, against the value gap."""
    def fractions(groups, key, target, among):
        """Per group of rows: arena fractions of trials with `among` in which A won and `target` says A."""
        result = []
        for group in groups:
            hits = {}
            for r in group:
                both, one, a_wins = outcome(r, key)
                ok = both if among == "both" else one
                hits.setdefault(r["arena"], []).extend((a_wins == target(r))[ok])
            result.append(interval([np.mean(h) for h in hits.values() if h]) if any(hits.values()) else (np.nan,) * 3)
        return np.array(result).T

    high = lambda r: r["gap"] > 0
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    panels = (("walk, tours differ", "step", "both", lambda r: r["walk"] and r["extra_steps_b_first"] != 0,
               lambda r: r["extra_steps_b_first"] > 0, "shorter tour"),
              ("walk, tours cost the same", "step", "both", lambda r: r["walk"] and r["extra_steps_b_first"] == 0, None, None),
              ("short plan, distances differ", "slot", "one", lambda r: not r["walk"] and r["extra_steps_to_b"] != 0,
               lambda r: r["extra_steps_to_b"] > 0, "nearer goal"))
    for ax, (title, key, among, keep, geometry, name) in zip(axes, panels):
        groups = [[r for r in rows if keep(r) and abs(r["gap"]) == g] for g in GAPS]
        for target, color, marker, label in ((high, "#d9480f", "o", "higher value"), (geometry, GOOD, "s", name)):
            if target:
                m, low, up = fractions(groups, key, target, among)
                ax.errorbar(range(len(GAPS)), m, yerr=[m - low, up - m], color=color, marker=marker, label=label)
        ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
        ax.set(xticks=range(len(GAPS)), xticklabels=[f"{g}\n({10 * g:g} nat)" for g in GAPS], xlabel="value difference (drive)",
               title=f"{'Which goal first?' if among == 'both' else 'Which goal is kept?'}\n{title}", ylim=(0, 1.04))
        ax.legend(frameon=False, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("fraction of trials (mean over arenas, 95% interval)")
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rows = load("exp4_scenarios")
    success(rows, out / "success_by_scenario.png")
    gallery(rows, out / "plans_by_scenario.png")
    belt(("side 5, route 7-9", "open field", "rooms", "3 goals", "backtrack", "side 10, route 10-13"), out / "belt_by_scenario.png")
    choice(load("exp5_value_scenarios"), out / "value_and_geometry.png")
