"""Experiment 6: does plan -> goal feedback keep the goals, or only the plan, over many environments?

Experiment 3 on mixed two-goal forks (`scenarios.population`), without the walk. The goal layer starts
uniform, relaxes with the drive on, then with the drive off. If it remembers goals, a goal place stays more
active than another place that the plan visits equally often; if it copies the plan, they are equal.
Run: python -m experiments.exp6_feedback_scenarios [n_arenas] [winding] [low_floor]
"""
from .common import mean_sem, n_arenas, run_jobs
import sys

import numpy as np

from gpcore import Config, readouts as ro, sim

from .scenarios import population

CONDITIONS = (("none", 0.0), ("linear", 1.0), ("linear", 3.0), ("log", 0.3))
READOUTS = ("planned_on", "planned_off", "kept", "share_on", "share_off", "path_share_off", "goal_over_path", "same_visits",
            "goal_visits", "path_visits")


def job(world, feedback, wPG, adj_noise=Config.adj_noise):
    """One arena, one feedback setting, two noise trials; on / off = end of the phase with / without drive."""
    cfg = Config(plan_feedback=feedback, certainty_baseline=wPG, goal_init="dynamic",
                 inhibition=None, adj_noise=adj_noise)              # as in experiment 4
    goals, A = world.desired_places, world.adjacency()
    out = sim.relax_schedule([world, world.without_drive()], cfg, batch=2)     # the state carries over
    (on, off), rG = out["rP"], out["rG"]
    path = ro.path(off)
    visits = (path[:, :, None] == np.arange(world.N)).sum(1)                   # (B, N): slots at each place
    is_goal = np.isin(np.arange(world.N), goals)
    z = np.log(rG[1])

    def log_ratio(on_goal, on_path):
        """Mean log rate of the goal places minus that of the path places, averaged over trials that have both."""
        both = on_goal.any(-1) & on_path.any(-1)
        gaps = [z[b, on_goal[b]].mean() - z[b, on_path[b]].mean() for b in np.nonzero(both)[0]]
        return np.mean(gaps) if gaps else np.nan

    return dict(arena=world.name, feedback=feedback, wPG=wPG, side=world.side,
                planned_on=ro.route_planned(on, A, world.start, goals),
                planned_off=ro.route_planned(off, A, world.start, goals),
                kept=(ro.path(on) == path).mean(-1),                           # slots that still plan the same place
                share_on=ro.goal_share(rG[0], goals), share_off=ro.goal_share(rG[1], goals),
                path_share_off=(rG[1] * (~is_goal & (visits > 0))).sum(-1) / rG[1].sum(-1),
                goal_over_path=log_ratio(is_goal & (visits > 0), ~is_goal & (visits > 0)),    # in nats
                same_visits=log_ratio(is_goal & (visits == 1), ~is_goal & (visits == 1)),     # both visited once
                goal_visits=visits[:, goals].mean(-1), path_visits=np.array([v[(v > 0) & ~is_goal].mean() for v in visits]))


if __name__ == "__main__":
    n = n_arenas()
    winding = "winding" in sys.argv                          # arenas in which walls dictate the route
    worlds = population(n // 2, True, winding) + population(n - n // 2, False, winding)
    low = "low_floor" in sys.argv                            # weights lowered less, see exp4_scenarios.config_of
    rows = run_jobs(job, [(w, *c) + (0.0,) * low for c in CONDITIONS for w in worlds],
                    "exp6_feedback_" + ("winding" if winding else "scenarios") + "_low_floor" * low)
    print(f"{n} arenas: mean+-sem over arenas\n{'feedback':8s}{'wPG':>6s}" + "".join(f"{k:>16s}" for k in READOUTS))
    for form, wPG in CONDITIONS:
        group = [r for r in rows if (r["feedback"], r["wPG"]) == (form, wPG)]
        # an arena without two comparable places has no ratio, and is left out of that column
        print(f"{form:8s}{wPG:6.2f}" + "".join(
            f"{mean_sem([r for r in group if not np.isnan(r[k]).any()], k):>16s}" for k in READOUTS))
