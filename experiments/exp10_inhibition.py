"""Experiment 10: by how much should the slot-to-slot weights be lowered?

They are lowered so that a slot cannot pass activity to a place that is not next to it. Experiment 9 showed that
the fixed amount of 0.02 also stops legal messages in large mazes. Compared here, on the two-goal task of the
dataset: 0.02, 0.005, c / N, and nothing at all. As a result, 0.25 / N is the default of the model.
Run: python -m experiments.exp10_inhibition     (after experiments 8 and 9; about half an hour)
"""
from .common import mean_sem, run_jobs
import numpy as np

from .exp4_scenarios import BY_SIZE, LOW_FLOOR, arena, job
from .exp8_dataset import band_of, pick

RULES = {"0.02": "B15", "0.005": "B15" + LOW_FLOOR} | {f"{c} / N": f"B15{BY_SIZE}{c}" for c in ("0.5", "0.25", "0")}
SIDES, N = (7, 10, 13), 60                                   # mazes per size


def illegal(row):
    """Per noise trial of a row: share of the steps of the first plan that are illegal, and whether any is."""
    A, plan = arena(row["cell"], row["seed"]).adjacency(), np.array(row["plan"])
    jumps = A[plan[:, :-1], plan[:, 1:]] == 0
    return dict(jumps=jumps.mean(-1), any_jump=jumps.any(-1))


if __name__ == "__main__":
    mazes = [(f"mazes {s}", i) for s in reversed(SIDES) for i in pick(N)]
    saved = {"0.02": "exp8_dataset", "0.005": "exp9_dataset"}
    rows = {rule: run_jobs(job, [(*m, condition) for m in mazes], saved.get(rule, "exp10_inhibition"))
            for rule, condition in RULES.items()}
    rows = {rule: [r | illegal(r) for r in group] for rule, group in rows.items()}
    columns = {"planned": "legal plan", "claimed": "both planned", "any_jump": "plans with jump", "jumps": "illegal steps", "reached": "reached"}
    for band in ("7-9", "10-13"):
        print(f"\nroute {band}, {N // 2} mazes per size: mean+-sem over mazes\n{'lowered by':14s}{'maze':>8s}" + "".join(f"{c:>17s}" for c in columns.values()))
        for side in SIDES:
            for rule, group in rows.items():
                group = [r for r in group if r["side"] == side and band_of(r) == band]
                print(f"{rule:14s}{f'{side}x{side}':>8s}" + "".join(f"{mean_sem(group, k):>17s}" for k in columns))
