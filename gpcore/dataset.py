"""The fixed set of mazes: 200 for every side length in SIDES, in data/mazes_<side>.jsonl.

    from gpcore.dataset import load
    worlds = load(10)                    # 200 `World`s, ready for `sim` and `draw`
    rows = load(10, as_rows=True)        # the same mazes as dicts, with generator settings and geometry

Every maze comes from `world.rooms_and_corridors`: open rooms joined by corridors one place wide. It has a start,
two goals on a fork (neither lies on the way to the other) and walls that lengthen the tour by at least 40%.
Half of the mazes of every size have a route of 7 to 9 steps, half of 10 to 13, so size and length are not
confounded. No two mazes are the same, not even after a rotation or reflection.

Rebuild all files with `python -m gpcore.dataset`. A line holds
    id, side, seed, band        band = allowed route length
    start, goals, K             K = route + 1 + 2 spare slots
    down, right                 one digit per place, row by row: 1 = wall towards the next row / next column
    open_share, room, loops     arguments of `rooms_and_corridors`
    route                       steps of the shortest path through both goals that never repeats a place
    detour, turns, options, forced     see `world.route_geometry`
"""
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .world import REVERSE, Goal, World, neighbour, route_geometry, scenario

DATA = Path(__file__).resolve().parent.parent / "data"
SIDES, BANDS, N_MAZES, SLACK = (7, 10, 13, 16), ((7, 9), (10, 13)), 200, 2


def make(side, band, seed):
    """One maze as a dict, or None if this seed finds no arena that passes the filters."""
    rng = np.random.default_rng([side, *band, seed])         # the settings vary from maze to maze
    rooms = dict(open_share=round(float(rng.uniform(0.3, 0.6)), 2), room=int(rng.integers(3, side // 2 + 1)), loops=0.7)
    try:
        w = scenario(seed, side=side, tour=band, slack=SLACK, rooms=rooms, detour=(1.4, np.inf), placements=100)
    except RuntimeError:
        return None
    digits = lambda action: "".join(str(int(x)) for x in w.walls[:, action])
    geometry = {k: round(float(v), 3) for k, v in route_geometry(w).items()}
    return dict(side=side, seed=seed, band=list(band), start=w.start, goals=w.desired_places, K=w.K,
                down=digits(0), right=digits(2), **rooms, route=w.K - 1 - SLACK, **geometry)


def to_world(row, value=0.6):
    """The `World` of one row; both goals get the same `value`."""
    side, N = row["side"], row["side"] ** 2
    walls = np.zeros((N, 4))
    for action, digits in ((0, row["down"]), (2, row["right"])):
        for i in np.nonzero(np.array(list(digits), int))[0]:
            j = neighbour(i, action, side)
            walls[i, action] = 1.0
            if j != i:                                       # a wall blocks both ways; the border has one side
                walls[j, REVERSE[action]] = 1.0
    return World(row["id"], side, row["K"], row["start"], [Goal(p, value) for p in row["goals"]], walls)


def load(side, as_rows=False):
    """All mazes of one size, as worlds or as the stored rows."""
    rows = [json.loads(line) for line in (DATA / f"mazes_{side}.jsonl").read_text().splitlines()]
    return rows if as_rows else [to_world(r) for r in rows]


def shape(world):
    """A key that is the same for two mazes exactly if one is a rotation or reflection of the other."""
    A, grid = world.adjacency().astype(np.int8), np.arange(world.N).reshape(world.side, world.side)
    views = [np.rot90(g, k).ravel() for g in (grid, grid.T) for k in range(4)]
    return min(A[np.ix_(v, v)].tobytes() for v in views)


def build(side, pool):
    """Generate and save the mazes of one size; seeds are used in order, repeated shapes are skipped."""
    rows, shapes = [], set()
    for band in BANDS:
        seed, wanted = 0, len(rows) + N_MAZES // len(BANDS)
        while len(rows) < wanted:
            for row in pool.map(partial(make, side, band), range(seed, seed + 40)):
                if row is None or len(rows) == wanted:
                    continue
                row = dict(id=f"m{side}_{len(rows):03d}", **row)
                key = shape(to_world(row))
                if key not in shapes:
                    shapes.add(key)
                    rows.append(row)
            seed += 40
    DATA.mkdir(exist_ok=True)
    (DATA / f"mazes_{side}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        for side in SIDES:
            rows = build(side, pool)
            means = {k: round(float(np.mean([r[k] for r in rows])), 2) for k in ("route", "detour", "turns", "options", "forced")}
            print(f"{side}x{side}: {len(rows)} mazes, mean geometry {means}", flush=True)
