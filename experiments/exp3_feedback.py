"""Experiment 3: what does plan -> goal feedback add?

By default the goal layer only follows its external drive. Here feedback is switched on, with the
same weight wPG at every place, and three things are measured: the plan with the drive on, what
remains after the drive is removed (persistence), and the walk of experiment 1.
Run: python -m experiments.exp3_feedback [n_arenas]
"""
from .common import mean_sem, n_arenas, run_jobs
from gpcore import Config, readouts as ro, sim
from gpcore.world import bench_suite

CONDITIONS = [("none", 0.0)] + [(form, w) for form in ("linear", "log") for w in (0.05, 0.3, 1.0, 3.0)]
READOUTS = ("claimed_on", "share_on", "claimed_off", "share_off", "reached")


def job(world, feedback, wPG):
    """One arena, one feedback setting. on / off = end of the relaxation with / without the drive."""
    cfg = Config(plan_feedback=feedback, certainty_baseline=wPG, goal_init="dynamic")
    goals = world.desired_places
    out = sim.relax_schedule([world, world.without_drive()], cfg)      # the state carries over
    row = dict(arena=world.name, feedback=feedback, wPG=wPG)
    for phase, rP, rG in zip(("on", "off"), out["rP"], out["rG"]):
        row[f"claimed_{phase}"] = ro.all_claimed(rP, goals)
        row[f"share_{phase}"] = ro.goal_share(rG, goals)               # 2 / N if the goal layer is uniform
    row["reached"] = ro.all_reached(sim.execute(world, 2 * world.K, cfg)["locs"], goals)
    return row


if __name__ == "__main__":
    n = n_arenas()
    rows = run_jobs(job, [(w, *c) for c in CONDITIONS for w in bench_suite(n)], f"exp3_feedback_n{n}")
    print(f"{'feedback':8s}{'wPG':>6s}" + "".join(f"{k:>15s}" for k in READOUTS))
    for form, wPG in CONDITIONS:
        group = [r for r in rows if (r["feedback"], r["wPG"]) == (form, wPG)]
        print(f"{form:8s}{wPG:6.2f}" + "".join(f"{mean_sem(group, k):>15s}" for k in READOUTS))
