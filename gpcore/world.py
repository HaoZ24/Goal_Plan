"""Grid arenas: walls, goals, distances and random generators.

A place is numbered row * side + col. Action a moves by MOVES[a], and walls[i, a] = 1 blocks action a
at place i. Leaving the grid means staying. The adjacency matrix includes staying in place.
"""
from dataclasses import dataclass, replace
from itertools import permutations
from typing import List, Optional

import numpy as np

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]     # (d_row, d_col) of the four actions
REVERSE = [1, 0, 3, 2]                         # the action that undoes each action


@dataclass
class Goal:
    """One goal. Its four properties are independent of each other."""
    place: int
    value: float = 0.6                  # sets the external drive
    certainty: Optional[float] = None   # plan -> goal weight wPG; None = the model's baseline
    recruit: float = 1.0                # goal -> plan weight wGP
    desired: bool = True                # False = latent: known to the model but not driven


@dataclass
class World:
    """An arena with a start place, goals, and the number of plan slots K to use in it."""
    name: str
    side: int
    K: int                              # slot 0 is the current place, so a plan has K - 1 steps
    start: int
    goals: List[Goal]
    walls: np.ndarray                   # (N, 4)
    nogoal_value: float = -0.6          # reward elsewhere (only the reference model reads it)

    @property
    def N(self):
        """Number of places."""
        return self.side ** 2

    @property
    def desired_places(self):
        """Places of the goals that are driven."""
        return [g.place for g in self.goals if g.desired]

    def adjacency(self):
        """(N, N) matrix: 1 where one step, or staying, leads from one place to the other."""
        return adjacency(self.walls, self.side)

    def with_values(self, *values):
        """The same arena with new goal values, in the order of `goals`."""
        return replace(self, goals=[replace(g, value=v) for g, v in zip(self.goals, values, strict=True)])

    def without_drive(self):
        """The same arena with every goal latent, i.e. the external drive switched off."""
        return replace(self, goals=[replace(g, desired=False) for g in self.goals])


# -------------------------------------------------------------------- geometry
def neighbour(i, a, side):
    """Place reached from i by action a, ignoring walls."""
    row, col = divmod(i, side)
    row = min(max(row + MOVES[a][0], 0), side - 1)
    col = min(max(col + MOVES[a][1], 0), side - 1)
    return row * side + col


def adjacency(walls, side):
    """(N, N) symmetric matrix of legal single steps, with ones on the diagonal."""
    A = np.eye(side * side)
    for i, a in zip(*np.nonzero(walls == 0)):           # every open (place, action) pair
        j = neighbour(i, a, side)
        A[i, j] = A[j, i] = 1.0
    return A


def distances(A, src):
    """Number of steps from `src` to every place (breadth-first search); -1 if unreachable."""
    d = np.full(len(A), -1)
    d[src], queue = 0, [src]
    for u in queue:                                     # the queue grows while it is being read
        for v in np.nonzero((A[u] > 0) & (d < 0))[0]:   # neighbours not reached yet
            d[v] = d[u] + 1
            queue.append(int(v))
    return d


def tour_costs(world):
    """{visiting order of the desired goals (tuple of places): number of steps from the start}."""
    A = world.adjacency()
    D = {p: distances(A, p) for p in [world.start] + world.desired_places}
    return {order: int(sum(D[p][q] for p, q in zip((world.start,) + order, order)))
            for order in permutations(world.desired_places)}


def order_asymmetry(world):
    """Two goals (A, B): extra steps of visiting B first. 0 = geometry does not favour an order."""
    a, b = world.desired_places
    costs = tour_costs(world)
    return costs[b, a] - costs[a, b]


def chain_exists(world):
    """Is there a path of exactly K places from the start through every goal, with no repeats?"""
    A = world.adjacency()

    def extend(path, missing):
        """Depth-first search over the ways to finish `path`; `missing` = goals still to visit."""
        left = world.K - len(path)
        if left == 0 or len(missing) > left:            # complete, or too few slots for the goals
            return not missing
        return any(extend(path + [j], missing - {j}) for j in np.nonzero(A[path[-1]])[0] if j not in path)

    return extend([world.start], set(world.desired_places) - {world.start})


# -------------------------------------------------------------------- arenas
def open_arena(side, K, start, places, values):
    """An arena without walls. With transposed goals, e.g. 2 and 10 on 5x5, both orders cost the same."""
    return World(f"open{side}x{side}", side, K, start, [Goal(p, v) for p, v in zip(places, values, strict=True)],
                 np.zeros((side * side, 4)))


def carve_maze(side, rng, loopiness):
    """Random maze: a spanning tree of corridors, then each remaining wall opens w.p. `loopiness`."""
    N = side * side
    step = [[neighbour(i, a, side) for a in range(4)] for i in range(N)]
    walls = np.array([[float(j != i) for j in step[i]] for i in range(N)])       # all closed inside

    def open_wall(i, a):
        """Remove a wall from both of its sides."""
        walls[i, a] = walls[step[i][a], REVERSE[a]] = 0.0

    stack = [int(rng.integers(N))]                      # random depth-first walk from a random place
    seen = set(stack)
    while stack:
        i = stack[-1]
        options = [a for a in range(4) if step[i][a] not in seen]      # `seen` includes i itself
        if not options:                                 # dead end: go back one place
            stack.pop()
            continue
        a = options[int(rng.integers(len(options)))]
        open_wall(i, a)
        seen.add(step[i][a])
        stack.append(step[i][a])
    for i in range(N):                                  # add loops
        for a in range(4):
            if walls[i, a] and rng.random() < loopiness:
                open_wall(i, a)
    return walls


def random_world(seed, side, K, loopiness=0.35, n_goals=2, value=0.6, min_dist=2, tries=50):
    """Random maze with random start and goals, all at least `min_dist` steps apart."""
    rng = np.random.default_rng(seed)
    for _ in range(tries):
        walls = carve_maze(side, rng, loopiness)
        A = adjacency(walls, side)
        start = int(rng.integers(side * side))
        far = np.nonzero(distances(A, start) >= min_dist)[0]           # candidate goal places
        if len(far) < n_goals:
            continue
        places = [int(p) for p in rng.choice(far, size=n_goals, replace=False)]
        if all(distances(A, p)[q] >= min_dist for i, p in enumerate(places) for q in places[i + 1:]):
            return World(f"random{side}x{side}_s{seed}", side, K, start, [Goal(p, value) for p in places], walls)
    raise RuntimeError(f"no arena found for seed {seed}")


def bench_suite(n, seed0=2000, sides=(5, 6), slacks=(0, 1, 2), max_K=9, min_tour=3):
    """`n` random two-goal arenas in which a plan without repeats exists.

    K = shortest tour + 1 + slack, at most `max_K`. Deterministic, and a shorter suite is the
    beginning of a longer one."""
    rng = np.random.default_rng(seed0)
    worlds, seed = [], seed0
    while len(worlds) < n:
        seed += 1
        side, slack = int(rng.choice(sides)), int(rng.choice(slacks))
        try:
            w = random_world(seed, side, max_K, loopiness=float(rng.uniform(0.15, 0.5)))
        except RuntimeError:
            continue
        tour = min(tour_costs(w).values())
        w = replace(w, K=tour + 1 + slack, name=f"bench{side}x{side}_s{seed}_K{tour + 1 + slack}_sl{slack}")
        if tour >= min_tour and w.K <= max_K and chain_exists(w):
            worlds.append(w)
    return worlds
