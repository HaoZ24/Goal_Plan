"""Analysis of a plan state rP (B, K, N) or a walk locs (T, B). One number per trial (B,).

`path_validity` alone cannot tell a good plan from one that stands still or goes back and forth
(both are legal), so report `self_avoiding_chain` or `dwell` next to it.
"""
import numpy as np


# -------------------------------------------------------------------- the plan
def path(rP):
    """Most active place of every slot, (B, K)."""
    return rP.argmax(-1)


def path_validity(rP, A):
    """Fraction of consecutive slots whose places are one legal step (or no step) apart."""
    p = path(rP)
    return A[p[:, :-1], p[:, 1:]].mean(-1)


def goal_slot(rP, place):
    """First slot that plans to be at `place`; -1 if no slot does.

    (An argmax over slots would return some slot even for a place the plan never visits.)"""
    hit = path(rP) == place
    return np.where(hit.any(-1), hit.argmax(-1), -1)


def all_claimed(rP, places):
    """Does the plan pass through every place in `places`?"""
    return np.all([goal_slot(rP, p) >= 0 for p in places], axis=0)


def self_avoiding_chain(rP, A, start, places):
    """Is the plan a legal path from `start` through all `places` that never repeats a place?"""
    p = path(rP)
    legal = (p[:, 0] == start) & (path_validity(rP, A) == 1)
    distinct = (np.diff(np.sort(p, axis=-1), axis=-1) > 0).all(-1)     # sorted neighbours all differ
    return legal & distinct & all_claimed(rP, places)


def route_planned(rP, A, start, places):
    """Is the plan a legal path from `start` until it has passed through all `places`?

    Milder than `self_avoiding_chain`: repeats are allowed, and slots after the last goal do not count."""
    p = path(rP)
    broken = np.cumsum(A[p[:, :-1], p[:, 1:]] == 0, axis=-1)           # illegal steps up to slot k + 1
    last = np.max([goal_slot(rP, q) for q in places], axis=0)          # slot in which the last goal is reached
    legal = broken[np.arange(len(p)), np.maximum(last, 1) - 1] == 0
    return legal & (p[:, 0] == start) & all_claimed(rP, places)


def dwell(rP):
    """Longest run of consecutive slots at the same place (1 = the plan always moves)."""
    p = path(rP)
    run = best = np.ones(len(p), dtype=int)
    for k in range(1, p.shape[1]):
        run = np.where(p[:, k] == p[:, k - 1], run + 1, 1)             # extend the run or restart it
        best = np.maximum(best, run)
    return best


def shift_consistency(rP):
    """Does the plan move like a conveyor belt? rP is (T, B, K, N), one plan per real step.

    Fraction of slots k whose place at time t is the place slot k + 1 had at t - 1 (last slot left out)."""
    p = path(rP)
    return (p[1:, :, :-1] == p[:-1, :, 1:]).mean((0, 2))


# -------------------------------------------------------------------- the goal layer
def goal_share(rG, places):
    """Fraction of goal-layer activity that sits on `places`; len(places) / N if uniform."""
    return rG[:, places].sum(-1) / rG.sum(-1)


# -------------------------------------------------------------------- the walk
def first_visit(locs, place):
    """Step at which the agent first stands on `place`; -1 if it never does."""
    hit = locs == place
    return np.where(hit.any(0), hit.argmax(0), -1)


def all_reached(locs, places):
    """Does the walk visit every place in `places`?"""
    return np.all([first_visit(locs, p) >= 0 for p in places], axis=0)
