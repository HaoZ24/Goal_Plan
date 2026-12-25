"""Numerical comparison with the original torch implementation (packages goalplan and pysta).

Those packages are not part of this repository; REF_DIR is the folder that contains them.
Both models get the same weights and replay the same noise, so any difference is in the dynamics.
Run: REF_DIR=/path/to/original python -m tests.compare_original
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["REF_DIR"])
import goalplan.agent as original
import goalplan.worlds as original_worlds
import torch

from gpcore import PRESETS, Config, GoalPlanModel
from gpcore.world import bench_suite

ITERS = 300             # iterations per relaxation: enough for the plan to form
TOLERANCE = 1e-4        # on rates; the original runs in float32


def original_agent(world, cfg, batch):
    """The original agent and world with the same parameters as `cfg`."""
    goals = [original_worlds.Goal(place=g.place, value=g.value, certainty=g.certainty,
                                  recruit=g.recruit, desired=g.desired) for g in world.goals]
    w = original_worlds.World(name=world.name, side_length=world.side, K=world.K, start=world.start, goals=goals,
                              walls=world.walls.astype(np.float32), nogoal_value=world.nogoal_value)
    kwargs = dict(iters_per_action=ITERS, tau=cfg.tau, rec_noise=cfg.rec_noise, adj_noise=cfg.adj_noise, beta=cfg.beta)
    if cfg.goal_layer:
        ep = cfg.attention_form == "Ep"                       # the original calls Ep "E with rG power 1"
        kwargs |= dict(goal_layer=True, coupling="attention", goal_assignment="slots", drive_form="ext",
                       drive_gain=cfg.drive_gain, null_logit=cfg.null_plan, null_logit_goal=cfg.null_goal,
                       fwd_self=cfg.fwd_self, certainty_baseline=cfg.certainty_baseline,
                       plan_feedback=cfg.plan_feedback, goal_init=cfg.goal_init,
                       attention_form="E" if ep else cfg.attention_form, attention_rg_power=1.0 if ep else None,
                       attention_beta=cfg.attention_beta, attention_eps=cfg.attention_eps)
    env = original_worlds.make_env(w, batch_size=batch)
    return original.GoalPlanAttractor(env, **kwargs), w


def run_original(agent, w, n_moves, drives):
    """Run the original and record its noise. Returns the states (T, ...) and the list of draws."""
    draws, randn = [], torch.randn

    def recording_randn(*args, **kwargs):
        """torch.randn that keeps a copy of what it returns."""
        draws.append(randn(*args, **kwargs))
        return draws[-1]

    torch.randn = recording_randn
    try:
        if drives:
            out = original.relax_schedule(agent, w, drives, ITERS)
        elif n_moves:
            out = original.execute(agent, w, [None] * n_moves, iters=ITERS, long_walk=True)
        else:
            out = original.relax(agent, w, iters=ITERS)
            out = dict(seg_rP=out["final_rP"][None], seg_rG=None if out["final_rG"] is None else out["final_rG"][None])
    finally:
        torch.randn = randn
    return out, [d.numpy() for d in draws]


def compare(label, world, cfg, n_moves=0, remove_drive=False, batch=4):
    """Run both implementations; print and check the largest difference in any rate."""
    torch.manual_seed(0)
    np.random.seed(0)
    agent, w = original_agent(world, cfg, batch)
    worlds = [world, world.without_drive()] if remove_drive else [world]
    drives = [torch.full((batch, world.N), 0.0) for _ in worlds] if remove_drive else None
    if remove_drive:                                          # first segment driven, second not
        for g in world.goals:
            drives[0][:, g.place] = cfg.drive_gain * g.value
    out, draws = run_original(agent, w, n_moves, drives)

    n_draws = len(out["seg_rP"]) * ITERS * (2 if cfg.goal_layer else 1)       # draws made by the dynamics
    replay = iter(draws[-n_draws:])                           # earlier ones belong to the set-up
    m = GoalPlanModel(world, cfg, batch, randn=lambda shape: next(replay).reshape(shape))
    blocks = (batch, m.K, m.N, m.K, m.N)                      # the original stores one dense (K N, K N) matrix
    Wf, Wb = agent.Wrec_fwd.numpy().reshape(blocks), agent.Wrec_bwd.numpy().reshape(blocks)
    for k in range(m.K - 1):
        m.Wf[:, k], m.Wb[:, k] = Wf[:, k + 1, :, k], Wb[:, k, :, k + 1]

    worst = 0.0
    for t, rP in enumerate(out["seg_rP"]):
        if n_moves and t:
            m.move()
            assert np.array_equal(m.loc, out["locs"][t]), f"{label}: the walks differ at step {t}"
        if remove_drive:
            m.set_goals(worlds[t])
        m.relax(ITERS)
        worst = max(worst, np.abs(m.r - rP).max())
        if cfg.goal_layer:
            worst = max(worst, np.abs(m.rG - out["seg_rG"][t]).max())
    print(f"{label:26s} largest difference {worst:.1e}")
    assert worst < TOLERANCE, label


if __name__ == "__main__":
    ours, theirs = bench_suite(20), [w for _, w, _ in original_worlds.bench_suite(20)]
    for a, b in zip(ours, theirs, strict=True):
        assert (a.name, a.K, a.start, a.desired_places) == (b.name, b.K, b.start, b.goal_places)
        assert np.array_equal(a.walls, b.walls)
    print("20 random arenas identical")

    compare("reference attractor", ours[0], PRESETS["elife"])
    for form, beta in (("A", 1), ("B", 15), ("P", 5), ("D", 5), ("E", 5), ("Ep", 5), ("E2", 5)):
        compare(f"form {form}", ours[1], Config(attention_form=form, attention_beta=float(beta)))
    compare("preset sep15", ours[1], PRESETS["sep15"])
    for feedback in ("none", "linear", "log"):                # the settings of experiment 3
        cfg = Config(plan_feedback=feedback, certainty_baseline=1.0, goal_init="dynamic")
        compare(f"{feedback} feedback, drive off", ours[1], cfg, remove_drive=True)
        compare(f"{feedback} feedback, walk", ours[2], cfg, n_moves=3)
    compare("standard point, walk", ours[2], Config(), n_moves=5)
    compare("forward self-support, walk", ours[2], PRESETS["B15"].with_(fwd_self=None), n_moves=5)
