"""Experiment 9: is it maze size and constraint that break a plan, or a constant in the weights?

In the original model all slot-to-slot weights are lowered by about 0.02 (`Config(inhibition=None)`), so a message to a place
is lost when the activity next to it is below 2% of the slot. At the start a slot is uniform and a place gets
(open sides) / N: below 2% in most places of a 13x13 maze, and first in corridors.
parts: which part of the weight noise matters, first plans only.   floor: experiments 4, 7 and 8 at a low floor.
Run: python -m experiments.exp9_message_floor     (after experiments 4, 7 and 8, which are the comparison)
"""
from .common import mean_sem, run_jobs
import numpy as np

from gpcore import Config, GoalPlanModel, readouts as ro
from gpcore.dataset import load

from .exp4_scenarios import LOW_FLOOR, drivers, failures, job
from .exp7_winding import GEOMETRY, OLD, narrowness, with_geometry
from .exp8_dataset import SIDES, band_of, pick
from .scenarios import CELLS, SPACE_CELLS

# mean lowering of the weights, width of their uniform noise, noise of the input, scaled with 49 / N?
PARTS = {"standard": (0.02, 0.01, 0.1, False), "no input noise": (0.02, 0.01, 0.0, False),
         "no weight noise": (0.02, 0.0, 0.1, False), "low floor": (0.005, 0.0, 0.1, False),
         "low floor, weight noise": (0.005, 0.01, 0.1, False), "floor x 49/N": (0.02, 0.01, 0.1, True)}
MODELS = ("B15", "self", "A", "clamped", "weak")


def plan_job(side, i, part):
    """The first plan in one maze of the dataset, with the weights of one entry of PARTS, two noise trials."""
    w, (floor, width, rec_noise, scaled) = load(side)[i], PARTS[part]
    A, scale = w.adjacency(), 49 / w.N if scaled else 1.0
    m = GoalPlanModel(w, Config(rec_noise=rec_noise), batch=2, seed=i)
    noise = np.random.default_rng(i).random((2, 2, w.K - 1, w.N, w.N)) - 0.5   # the same draw for every part
    m.Wf, m.Wb = A + scale * (width * noise[0] - floor), A.T + scale * (width * noise[1] - floor)
    m.Wf[:, :, np.arange(w.N), np.arange(w.N)] = 0.0                           # fwd_self, as in the model
    m.relax()
    return dict(side=side, i=i, part=part, planned=ro.route_planned(m.r, A, w.start, w.desired_places))


def compare(title, groups, columns=("planned", "reached")):
    """One line per (label, standard rows, low floor rows): both means and the paired difference over arenas."""
    print(f"\n{title}\n{'':32s}{'arenas':>7s}" + "".join(f"{k + ', standard':>20s}{'low floor':>15s}{'difference':>15s}" for k in columns))
    for label, old, new in groups:
        old, new = [{(r["cell"], r["seed"]): r for r in rows} for rows in (old, new)]
        both = sorted(old.keys() & new.keys())
        print(f"{label:32s}{len(both):7d}", end="")
        for k in columns:
            gain = [{k: np.mean(new[b][k]) - np.mean(old[b][k])} for b in both]
            print(f"{mean_sem([old[b] for b in both], k):>20s}{mean_sem([new[b] for b in both], k):>15s}{mean_sem(gain, k):>15s}", end="")
        print()


if __name__ == "__main__":
    parts = run_jobs(plan_job, [(s, i, p) for s in SIDES[:3] for p in PARTS for i in pick(80)], "exp9_parts")
    print("first plan legal, 7-9 | 10-13 steps, 40 mazes each\n" + " " * 26 + "".join(f"{s}x{s}".rjust(16) for s in SIDES[:3]))
    for p in PARTS:
        legal = {(s, short): np.mean([r["planned"] for r in parts if (r["side"], r["part"], r["i"] < 100) == (s, p, short)])
                 for s in SIDES[:3] for short in (True, False)}
        print(f"{p:26s}" + "".join(f"{legal[s, True]:9.2f} | {legal[s, False]:.2f}" for s in SIDES[:3]))

    # the arenas of experiments 8, 7 and 4 again; the standard rows are read from there
    low = "B15" + LOW_FLOOR
    mazes = [(f"mazes {s}", i) for s in SIDES for i in pick(100 if s < 16 else 40)]
    models = [(f"mazes {s}", i, m) for m in MODELS[1:] for s in SIDES[:2] for i in pick(40)]
    spaces = [(c, seed) for c in OLD + tuple(SPACE_CELLS) for seed in range(40)]
    cells = [(c, seed) for c in CELLS for seed in range(20)]
    new = {"exp8": run_jobs(job, [(*a, low) for a in mazes] + [(c, i, m + LOW_FLOOR) for c, i, m in models], "exp9_dataset"),
           "exp7": run_jobs(job, [(*a, low) for a in spaces], "exp9_spaces"),
           "exp4": run_jobs(job, [(*a, low) for a in cells], "exp9_cells")}
    old = {"exp8": run_jobs(job, [(*a, "B15") for a in mazes] + models, "exp8_dataset"),
           "exp7": run_jobs(job, [(*a, "B15") for a in spaces if a[0] in OLD], "exp4_scenarios")
           + run_jobs(job, [(*a, "B15") for a in spaces if a[0] not in OLD], "exp7_winding"),
           "exp4": run_jobs(job, [(*a, "B15") for a in cells], "exp4_scenarios")}

    of = lambda rows, **want: [r for r in rows if all(r[k] == v for k, v in want.items())]
    for b in ("7-9", "10-13"):
        compare(f"dataset, route {b}", [(f"{s}x{s}", *[[r for r in of(x["exp8"], side=s) if r["condition"].startswith("B15") and band_of(r) == b]
                                                    for x in (old, new)]) for s in SIDES])
        compare(f"models, 7x7 and 10x10, route {b}", [(m, *[[r for r in x["exp8"] if r["condition"] in (m, m + LOW_FLOOR) and r["side"] < 13
                                                           and r["seed"] in pick(40) and band_of(r) == b] for x in (old, new)]) for m in MODELS])
    compare("spaces of experiment 7, 10x10", [(c, of(old["exp7"], cell=c), of(new["exp7"], cell=c)) for c in OLD + tuple(SPACE_CELLS)])
    compare("cells of experiment 4", [(c, of(old["exp4"], cell=c), of(new["exp4"], cell=c)) for c in CELLS])

    forks = lambda rows: [r for r in rows if r["n_goals"] == 2 and "same path" not in r["cell"] and "slack" not in r["cell"]]
    sets = {"dataset": ("exp8", ("route", "side") + GEOMETRY), "spaces": ("exp7", ("route",) + GEOMETRY)}
    print("\nchange per unit of each driver, others fixed: slope [95% interval]")
    for name, (key, names) in sets.items():
        for floor, rows in (("standard", old[key]), ("low floor", new[key])):
            rows = with_geometry(forks([r for r in rows if r["condition"].startswith("B15")]))
            for k in ("planned", "reached"):
                print(f"{name}, {floor}, {k}: " + "  ".join(f"{d} {s:+.3f} [{a:+.3f}, {b:+.3f}]" for d, (s, a, b) in drivers(rows, k, names).items()))
            plans, jumps, approach = failures(rows)
            print(f"  first plans {dict(plans)}\n  first jump {dict(jumps)}\n  closest approach {dict(sorted(approach.items()))}")
            print("  narrow places at the ends of a jump %.2f, anywhere in these plans %.2f (%d plans)" % narrowness(rows))
