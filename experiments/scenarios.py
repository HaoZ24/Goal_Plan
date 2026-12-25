"""Scenario cells for experiments 4 to 6. In CELLS one geometric factor varies at a time around a
centre; `population` mixes them.

Centre: 7x7 maze of medium openness, two goals that need a fork, a 7 to 9 step route, two spare slots.
Maze size and route length are crossed, because in random mazes a larger maze also means a longer route.
Every arena passes the filters of `gpcore.world.scenario`; run this file to see how many draws they reject.
Run: python -m experiments.scenarios
"""
from collections import Counter
from functools import lru_cache

import numpy as np

from gpcore.world import order_asymmetry, scenario

SIDES, TOURS = (5, 7, 10), ((4, 6), (7, 9), (10, 13))
CENTRE = dict(side=7, tour=(7, 9))
CELLS = {f"side {s}, route {t[0]}-{t[1]}": dict(side=s, tour=t) for s in SIDES for t in TOURS}
CELLS |= {name: CENTRE | change for name, change in {
    "sparse loops": dict(loopiness=0.1), "open field": dict(loopiness=1.0), "rooms": dict(loopiness="rooms"),
    "1 goal": dict(n_goals=1), "3 goals": dict(n_goals=3), "4 goals, route 10-13": dict(n_goals=4, tour=(10, 13)),
    "slack 0": dict(slack=0), "slack 5": dict(slack=5), "slack 10": dict(slack=10),
    "same path": dict(layout="line"), "clustered": dict(layout="cluster"), "backtrack": dict(layout="backtrack"),
}.items()}


@lru_cache(maxsize=None)
def arena(cell, seed):
    """Arena number `seed` of a cell. Cells use different seeds, so no maze is shared between them."""
    return scenario(10_000 * list(CELLS).index(cell) + seed, **CELLS[cell])


@lru_cache(maxsize=None)
def population(n, equal_cost, seed0=900_000):
    """`n` two-goal forks of mixed size (5, 7, 10), openness and route length (4 to 9), two spare slots.

    equal_cost: keep the arenas in which both visiting orders take equally many steps, or the others."""
    rng, worlds, seed = np.random.default_rng(seed0), [], seed0
    while len(worlds) < n:
        seed += 1
        w = scenario(seed, side=int(rng.choice(SIDES)), loopiness=(0.1, 0.35, 1.0, "rooms")[rng.integers(4)],
                     tour=TOURS[rng.integers(2)])
        if (order_asymmetry(w) == 0) == equal_cost:
            worlds.append(w)
    return worlds


if __name__ == "__main__":
    print(f"{'cell':24s}{'K':>10s}{'walls open':>12s}  draws, by outcome (20 arenas)")
    for i, (cell, factors) in enumerate(CELLS.items()):
        log = Counter()
        worlds = [scenario(10_000 * i + seed, rejected=log, **factors) for seed in range(20)]
        K = [w.K for w in worlds]
        inner = 4 * worlds[0].side * (worlds[0].side - 1)                          # walls counted from both sides
        opened = np.mean([(w.adjacency().sum() - w.N) / inner for w in worlds])    # 1 = no walls at all
        print(f"{cell:24s}{f'{min(K)}-{max(K)}':>10s}{opened:12.2f}  {dict(log.most_common())}", flush=True)
