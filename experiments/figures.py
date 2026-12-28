"""Figures of experiments 4 to 12, from the saved rows (needs matplotlib; run the experiments first).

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

from gpcore import readouts as ro, sim
from gpcore.dataset import BANDS
from gpcore.draw import draw_world, legend_handles
from gpcore.world import all_distances, route_geometry, tour_costs

from .exp4_scenarios import CONDITIONS, LOW_FLOOR
from .exp5_value_scenarios import GAPS, outcome
from .exp8_dataset import SIDES as MAZE_SIDES
from .exp11_subsets import RULES, SHARES, SIDES as MAIN_SIDES, judge, world
from .exp12_breaks import held_out
from .scenarios import CELLS, SIDES, SPACES, TOURS, arena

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
def first_plan(ax, row, title=""):
    """The first plan of a row (first noise trial); the title says if it is a legal route and if the walk succeeded."""
    draw_world(ax, arena(row["cell"], row["seed"]), plan=row["plan"][0])
    planned, reached = row["planned"][0], row["reached"][0]
    ax.set_title(f"{title}plan {'ok' if planned else 'broken'}, walk {'reached all' if reached else 'failed'}",
                 fontsize=9, color=GOOD if planned and reached else BAD if not reached else "black")


def dataset_plans(rows, path, seeds=(0, 1, 2, 100, 101, 102), condition="B15"):
    """First plans in the first mazes of both route length bands, one line per maze size of the dataset."""
    of = {(r["side"], r["seed"]): r for r in rows if r["condition"] == condition}
    fig, axes = plt.subplots(len(MAZE_SIDES), len(seeds), figsize=(14.1, 10.8))
    fig.subplots_adjust(left=0.025, right=0.995, top=0.97, bottom=0.04, wspace=0.06, hspace=0.14)
    for line, side in zip(axes, MAZE_SIDES):
        for ax, seed in zip(line, seeds):
            first_plan(ax, of[side, seed])
        line[0].set_ylabel(f"{side}x{side}", fontsize=10)
    fig.legend(handles=legend_handles(), ncols=3, loc="lower center", fontsize=10, frameon=False)
    fig.savefig(path, dpi=130)


def gallery(rows, path):
    """The first plan in the first two arenas of every cell, and whether the walk then reached all goals."""
    of = {(r["cell"], r["seed"]): r for r in rows if r["condition"] == "B15"}
    fig, axes = plt.subplots(6, 7, figsize=(15, 15.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.04, wspace=0.08, hspace=0.24)
    for i, cell in enumerate(CELLS):
        for seed in (0, 1):
            first_plan(axes[2 * (i // 7) + seed, i % 7], of[cell, seed], f"{cell}\n" if seed == 0 else "")
    fig.legend(handles=legend_handles(), ncols=3, loc="lower center", fontsize=10, frameon=False)
    fig.savefig(path, dpi=130)


def spaces(cells, path, seeds=range(6)):
    """The given arenas of each cell with one cheapest tour, and how much the walls lengthen it."""
    n = len(seeds)
    fig, axes = plt.subplots(len(cells), n, figsize=(2.3 * n + 0.3, 2.6 * len(cells) + 0.4))
    fig.subplots_adjust(left=0.025, right=0.995, top=1 - 0.3 / fig.get_figheight(), bottom=0.45 / fig.get_figheight(),
                        wspace=0.06, hspace=0.14)
    for line, cell in zip(axes, cells):
        for seed, ax in zip(seeds, line):
            w = arena(cell, seed)
            costs, D = tour_costs(w), all_distances(w.adjacency())
            tour = [w.start]
            for goal in min(costs, key=costs.get):
                while tour[-1] != goal:                      # any neighbour one step closer to the goal
                    tour.append(int(np.nonzero((D[tour[-1]] == 1) & (D[goal] == D[goal, tour[-1]] - 1))[0][0]))
            draw_world(ax, w, loc=w.start, walk=tour)
            geometry = route_geometry(w)
            ax.set_title(f"{len(tour) - 1} steps, {geometry['detour']:.1f}x, {geometry['turns']} turns", fontsize=9)
        line[0].set_ylabel(cell, fontsize=10)
    handles = legend_handles(plan=False, walk=True)
    handles[-1].set_label("a shortest tour (steps, times the length without walls, fewest turns)")
    fig.legend(handles=handles, ncols=3, loc="lower center", fontsize=10, frameon=False)
    fig.savefig(path, dpi=130)


def belt(cells, path, seed=0):
    """The plan after every second real step, in one arena of each given cell: does it only shift?"""
    height = 2.5 * len(cells)
    fig, axes = plt.subplots(len(cells), 6, figsize=(14, height))
    fig.subplots_adjust(left=0.03, right=0.99, top=1 - 0.35 / height, bottom=0.45 / height, wspace=0.06, hspace=0.12)
    for line, cell in zip(axes, cells):
        w = arena(cell, seed)
        out = sim.execute(w, 10, CONDITIONS["B15"], batch=2, seed=seed)       # the noise of experiment 4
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


def constraint(space_rows, old_rows, maze_rows, path):
    """Left: winding against straight and old 10x10 arenas of the same route length. Right: the dataset, by size."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), width_ratios=(1.4, 1), layout="constrained")
    rows = [r for r in old_rows if r["cell"].startswith("side 10, route") and r["route"] >= 7] + space_rows
    cells = [f"{name}, route {band}" for band in ("7-9", "10-13")
             for name in ("side 10", "straight", "big rooms", "rooms + corridors", "corridors only")]
    y = -np.arange(len(cells)) - np.repeat((0, 0.6), 5)                        # a gap between the two lengths
    for key, color, marker, label, shift in (("chance", GREY, "x", "random walk", 0),
                                             ("planned", "#d98a00", "s", "first plan is a legal route", 0.16),
                                             ("reached", GOOD, "o", "walk reached both goals", -0.16)):
        dots(left, y + shift, [per_arena(rows, key, cell=c, condition="B15") for c in cells], color, marker, label)
    left.set(yticks=y, yticklabels=[c.replace("side 10", "old arenas") for c in cells], xlim=(-0.03, 1.03),
             xlabel="fraction (mean over arenas, 95% interval)", title="10x10, by how strongly space dictates the route")
    left.legend(frameon=False, loc="lower right", fontsize=9)
    for (a, b), style in zip(BANDS, ("-", "--")):
        for key, color, marker in (("planned", "#d98a00", "s"), ("reached", GOOD, "o"), ("chance", GREY, "x")):
            groups = [per_arena([r for r in maze_rows if a <= r["route"] <= b], key, side=s, condition="B15") for s in MAZE_SIDES]
            m, low, high = np.array([interval(g) for g in groups]).T
            right.errorbar(np.arange(len(MAZE_SIDES)) + 0.05 * (a > 7), m, yerr=[m - low, high - m], ls=style, marker=marker, color=color)
        right.plot([], [], color="k", ls=style, label=f"route {a}-{b}")
    right.set(xticks=range(len(MAZE_SIDES)), xticklabels=[f"{s}x{s}" for s in MAZE_SIDES], ylim=(-0.02, 1.03), title="Dataset, by maze size")
    right.legend(frameon=False, loc="upper right")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is left else "y", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=150)


def message_floor(standard, low, path):
    """Experiment 9: legal first plans and successful walks by maze size, at the standard and at a low floor."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    shared = {(r["side"], r["seed"]) for r in low if r["condition"] == "B15" + LOW_FLOOR}
    for ax, key, title in zip(axes, ("planned", "reached"), ("First plan is a legal route", "Walk reached both goals")):
        for i, (rows, condition, color, name) in enumerate(((standard, "B15", BAD, "weights lowered by 0.02 (standard)"),
                                                            (low, "B15" + LOW_FLOOR, GOOD, "lowered by 0.005"))):
            for j, ((a, b), style, marker) in enumerate(zip(BANDS, ("-", "--"), "os")):
                groups = [per_arena([r for r in rows if a <= r["route"] <= b and (r["side"], r["seed"]) in shared],
                                    key, side=s, condition=condition) for s in MAZE_SIDES]
                m, down, up = np.array([interval(g) for g in groups]).T
                ax.errorbar(np.arange(len(MAZE_SIDES)) + 0.05 * (2 * i + j - 1.5), m, yerr=[m - down, up - m], color=color,
                            ls=style, marker=marker, label=f"{name}, route {a}-{b}")
        ax.set(xticks=range(len(MAZE_SIDES)), xticklabels=[f"{s}x{s}" for s in MAZE_SIDES], ylim=(-0.02, 1.03), title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.7)
    axes[0].set_ylabel("fraction (mean over mazes, 95% interval)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)


def subset_plans(rows, path, share=0.5, seeds=(0, 1, 2, 100, 101, 102)):
    """Experiment 11: first plans in the first mazes of each size. The best subset is the one with the highest value."""
    fig, axes = plt.subplots(len(MAIN_SIDES), len(seeds), figsize=(14.1, 8.1))
    fig.subplots_adjust(left=0.025, right=0.995, top=0.965, bottom=0.05, wspace=0.06, hspace=0.14)
    of = {(r["side"], r["i"]): r for r in rows if r["condition"] == RULES["0.25 / N"] and r["share"] == share and r["value"] is None and not r["walk"]}
    for line, side in zip(axes, MAIN_SIDES):
        for ax, i in zip(line, seeds):
            r = of[side, i]
            draw_world(ax, world(side, i, share, None), plan=r["plan"][0])
            text = f"legal, {r['worth'][0]:.0%} of best value" if r["legal"][0] else f"broken after {r['taken'][0]} of {r['listed'][0]}"
            ax.set_title(f"{text} (best: {r['n_best']})", fontsize=9, color=GOOD if r["legal"][0] else BAD)
        line[0].set_ylabel(f"{side}x{side}", fontsize=10)
    fig.legend(handles=legend_handles(), ncols=3, loc="lower center", fontsize=10, frameon=False)
    fig.savefig(path, dpi=130)


def subset_summary(rows, path, share=0.5):
    """Experiment 11. Left: is the first plan legal, by plan length? Right: value of legal plans against policies."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    rows = [r for r in rows if r["value"] is None and not r["walk"]]
    for (rule, condition), color, marker in zip(RULES.items(), (GOOD, BAD, GREY), "osD"):
        for side, style in zip(MAIN_SIDES, (":", "--", "-")):
            groups = [[r for r in rows if (r["condition"], r["side"], r["share"]) == (condition, side, s)] for s in SHARES]
            m, low, high = np.array([interval([np.mean(r["legal"]) for r in g]) for g in groups]).T
            left.errorbar([np.mean([r["T"] for r in g]) for g in groups], m, yerr=[m - low, high - m], color=color, marker=marker, ls=style,
                          label=f"{side}x{side}, lowered by {rule}")
    left.set(xlabel="steps in the plan (a third, half, two thirds of the full tour)", ylabel="first plan is a legal path", ylim=(-0.02, 1.03),
             title="Does the plan hold together?")
    left.legend(frameon=False, fontsize=8, loc="upper right")
    names = {"worth": "model", "p_nearest": "nearest first", "p_dearest": "most valuable first", "p_random": "random order"}
    for j, (key, color, marker) in enumerate(zip(names, (GOOD, "#d98a00", "#7a4fa3", GREY), "os^x")):
        for x, side in enumerate(MAIN_SIDES):
            group = [r for r in rows if (r["condition"], r["side"], r["share"]) == (RULES["0.25 / N"], side, share) and any(r["legal"])]
            if len(group) > 2:                               # policies on exactly the mazes with a legal plan
                m, low, high = interval([np.mean(np.broadcast_to(r[key], 2)[r["legal"]]) for r in group])
                right.errorbar(x + 0.12 * (j - 1.5), m, yerr=[[m - low], [high - m]], color=color, marker=marker, label=names[key] if x == 0 else None)
    right.axhline(1, color="k", lw=0.8, ls=":")
    right.set(xticks=range(len(MAIN_SIDES)), xticklabels=[f"{s}x{s}" for s in MAIN_SIDES], ylim=(0, 1.05), ylabel="value collected / best possible",
              title="Legal plans: how good is the chosen subset?")
    right.legend(frameon=False, fontsize=9, loc="lower left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=150)


def breaks_compared(rows, path, n=6):
    """Experiment 12: first plans of the standard and the new model in the same mazes, the first ones of the test set."""
    fig, axes = plt.subplots(4, n, figsize=(14.1, 10.8))
    fig.subplots_adjust(left=0.025, right=0.995, top=0.97, bottom=0.04, wspace=0.06, hspace=0.14)
    of = {(r["side"], r["i"], r["model"]): r for r in rows if r["share"] == 0.5 and not r["walk"]}
    seeds = [i for pair in zip(held_out(60)[:n // 2], held_out(60)[30:]) for i in pair]
    for j, (side, model) in enumerate((s, m) for s in (7, 10) for m in ("standard", "both")):
        for ax, i in zip(axes[j], seeds):
            r = of[side, i, model]
            draw_world(ax, world(side, i, 0.5, None), plan=r["plan"][0])
            text = "legal" if r["legal"][0] else "broken"
            ax.set_title(f"{text}, {r['worth'][0]:.0%} of best value", fontsize=9, color=GOOD if r["legal"][0] else BAD)
        axes[j, 0].set_ylabel(f"{side}x{side}, {'standard' if model == 'standard' else 'new'}", fontsize=10)
    fig.legend(handles=legend_handles(), ncols=3, loc="lower center", fontsize=10, frameon=False)
    fig.savefig(path, dpi=130)


def breaks_summary(rows, path):
    """Experiment 12: broken first plans, and value collected before the break, against the length of the plan."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    rows = [r for r in rows if not r["walk"] and r["side"] <= 10]
    for ax, key, title in zip(axes, ("broken", "worth"), ("First plan is broken", "Value before the break / best possible")):
        for model, color, name in (("standard", BAD, "standard"), ("both", GOOD, "new")):
            for side, style, marker in zip(MAIN_SIDES, (":", "--", "-"), "osD"):
                groups = [[r for r in rows if (r["model"], r["side"], r["share"]) == (model, side, s)] for s in SHARES]
                m, low, high = np.array([interval([np.mean(r[key]) for r in g if not np.isnan(r[key]).any()]) for g in groups]).T
                ax.errorbar([np.mean([r["T"] for r in g]) for g in groups], m, yerr=[m - low, high - m], color=color, ls=style,
                            marker=marker, label=f"{name}, {side}x{side}")
        ax.set(xlabel="steps in the plan", ylim=(-0.02, 1.03), title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.7)
    axes[0].set_ylabel("fraction (mean over mazes, 95% interval)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False, fontsize=9)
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
    spaces(("side 10, route 10-13",) + tuple(f"{s}, route 10-13" for s in SPACES), out / "spaces.png")
    spaces([f"mazes {side}" for side in MAZE_SIDES], out / "dataset.png", seeds=(0, 1, 2, 100, 101, 102))
    constraint(load("exp7_winding"), rows, load("exp8_dataset"), out / "constraint.png")
    dataset_plans(load("exp8_dataset"), out / "plans_dataset.png")
    choice(load("exp5_value_winding"), out / "value_and_geometry_dataset.png")
    message_floor(load("exp8_dataset"), load("exp9_dataset"), out / "message_floor.png")
    dataset_plans(load("exp9_dataset"), out / "plans_dataset_low_floor.png", condition="B15" + LOW_FLOOR)
    subsets = [judge(r) for r in load("exp11_subsets")]
    subset_plans(subsets, out / "subset_plans.png")
    subset_summary(subsets, out / "subset_summary.png")
    breaks = [judge(r) for r in load("exp12_breaks")]
    for r in breaks:
        r["broken"] = [not x for x in r["legal"]]
    breaks_compared(breaks, out / "breaks_compared.png")
    breaks_summary(breaks, out / "breaks_summary.png")
