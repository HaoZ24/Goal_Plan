"""Drivers: run the model through a sequence of goal inputs, or let it walk.

Both return a dict with rP (T, B, K, N) and rG (T, B, N), the state at the end of each relaxation.
"""
import numpy as np

from .model import GoalPlanModel
from .readouts import all_reached


def relax_schedule(worlds, cfg=None, batch=16, seed=0):
    """One relaxation per world in `worlds`, without a reset in between.

    The worlds may differ only in their goals. Use it for persistence (drop the drive in the
    second world) and hysteresis (sweep a value up and down); [world] is a single relaxation."""
    m = GoalPlanModel(worlds[0], cfg, batch, seed)
    rP, rG = [], []
    for w in worlds:
        m.set_goals(w)
        m.relax()
        rP.append(m.r)                                        # each iteration makes new arrays: no copy
        rG.append(m.rG)
    return dict(rP=np.array(rP), rG=np.array(rG))


def execute(world, n_steps, cfg=None, batch=16, seed=0, actions=None, stop_when_done=False, collect=False):
    """Relax, then `n_steps` times: take a real step and relax again, with a constant goal input.

    `actions` gives the place to go to at each step; by default the agent follows its own plan.
    `stop_when_done` ends the walk (fewer than n_steps) once every trial has visited all desired goals.
    `collect`: a goal is used up when the agent stands on it, i.e. its drive is switched off in that trial.
    Also returns locs (n_steps + 1, B), the place at each relaxation."""
    m = GoalPlanModel(world, cfg, batch, seed)
    rP, rG, locs = [], [], []
    for t in range(n_steps + 1):
        if t > 0:                                             # the first relaxation is at the start
            m.move(None if actions is None else actions[t - 1])
        if collect and t > 0:                                 # a trial has its own drive: ext becomes (B, N)
            m.ext = np.where(np.arange(m.N) == m.loc[:, None], 0.0, m.ext)
        m.relax()
        rP.append(m.r)
        rG.append(m.rG)
        locs.append(m.loc)
        if stop_when_done and all_reached(np.array(locs), world.desired_places).all():
            break
    return dict(rP=np.array(rP), rG=np.array(rG), locs=np.array(locs))
