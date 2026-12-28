"""Experiment 8: plan and walk on the fixed dataset (gpcore/dataset.py), for every maze size.

Route length has the same distribution at every size, so a difference between sizes is due to size.
Run: python -m experiments.exp8_dataset [mazes per size, 200 = all]
     (16x16 is slow and uses a fifth of them; the other models use 40 mazes of 7x7 and 10x10)
"""
from .common import mean_sem, n_arenas, run_jobs
import numpy as np

from gpcore.dataset import BANDS, N_MAZES

from .exp4_scenarios import drivers, failures, job
from .exp7_winding import GEOMETRY, narrowness, with_geometry

SIDES = (7, 10, 13, 16)
MODELS = ("B15", "self", "A", "clamped", "weak", "short shift")


def pick(n):
    """`n` maze numbers, half from each route length band: the first ones of either half of the file."""
    return [half + i for half in (0, N_MAZES // 2) for i in range(n // 2)]


def band_of(row):
    """Route length band of a row, as text."""
    return next(f"{a}-{b}" for a, b in BANDS if a <= row["route"] <= b)


if __name__ == "__main__":
    n = n_arenas(200)
    jobs = [(f"mazes {side}", i, "B15") for side in SIDES for i in pick(n if side < 16 else n // 5)]
    jobs += [(f"mazes {side}", i, m) for m in MODELS[1:] for side in SIDES[:2] for i in pick(min(n, 40))]
    rows = run_jobs(job, jobs, "exp8_dataset")
    standard = with_geometry([r for r in rows if r["condition"] == "B15"])

    columns = ("claimed", "planned", "reached", "fraction", "chance")
    print(f"standard model: mean+-sem over mazes\n{'':24s}{'mazes':>6s}" + "".join(f"{k:>15s}" for k in columns))
    for side in SIDES:
        for a, b in BANDS:
            group = [r for r in standard if r["side"] == side and band_of(r) == f"{a}-{b}"]
            print(f"{f'{side}x{side}, route {a}-{b}':24s}{len(group):6d}" + "".join(f"{mean_sem(group, k):>15s}" for k in columns))
    print(f"\nreached both goals, by model, on the same mazes\n{'':24s}" + "".join(f"{m:>15s}" for m in MODELS))
    for side in SIDES[:2]:
        for a, b in BANDS:
            print(f"{f'{side}x{side}, route {a}-{b}':24s}" + "".join(
                f"{mean_sem([r for r in rows if r['side'] == side and band_of(r) == f'{a}-{b}' and r['condition'] == m and r['seed'] in pick(min(n, 40))], 'reached'):>15s}"
                for m in MODELS))
    print("\nchange per unit of each driver, others fixed: slope [95% interval]")
    for key in ("planned", "reached"):
        print(f"{key:10s}" + "  ".join(f"{d} {s:+.3f} [{a:+.3f}, {b:+.3f}]"
                                       for d, (s, a, b) in drivers(standard, key, ("route", "side") + GEOMETRY).items()))
    legal = [q for r in standard for p, q in zip(r["planned"], r["reached"]) if p]
    broken = [q for r in standard for p, q in zip(r["planned"], r["reached"]) if not p]
    print(f"\nreached both if the first plan is legal {np.mean(legal):.2f} ({len(legal)}), if not {np.mean(broken):.2f} ({len(broken)})")
    plans, jumps, approach = failures(standard)
    print(f"first plans {dict(plans)}\nfirst jump relative to the goals {dict(jumps)}\n"
          f"(first plan legal, closest approach to a missed goal) {dict(sorted(approach.items()))}")
    print("narrow places at the ends of a jump %.2f, anywhere in these plans %.2f (%d plans)" % narrowness(standard))
