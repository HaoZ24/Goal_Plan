"""Self-contained checks of the model, a few seconds in total. Run: python -m tests.test_core"""
import numpy as np

from gpcore import PRESETS, dataset, Config, GoalPlanModel, readouts as ro, sim
from gpcore.model import attention_share
from gpcore.world import (Goal, World, all_distances, bench_suite, distances, layout_of, open_arena,
                          rooms_and_corridors, route_geometry, scenario, simple_tour, spread, subset_costs, tour_costs)

WORLD = open_arena(side=4, K=7, start=0, places=(2, 8), values=(0.6, 0.5))


def test_goal_fixed_point():
    """Without noise, the goal layer stays exactly where it is initialised."""
    m = GoalPlanModel(WORLD, Config(rec_noise=0.0), batch=1)
    m.zG = start = m._goal_fixed_point()
    m._goal_step()
    assert np.allclose(m.zG, start, atol=1e-9)


def test_normalisation():
    """Rates of a slot, and of the goal layer, sum to at most 1; the null option holds the rest."""
    out = sim.relax_schedule([WORLD], Config(iters=100))
    assert (out["rP"].sum(-1) <= 1 + 1e-9).all() and (out["rG"].sum(-1) <= 1 + 1e-9).all()


def test_weights():
    """Illegal moves have slightly negative weights; forward self-support is exactly `fwd_self`."""
    m = GoalPlanModel(WORLD, Config(inhibition=None))                         # the original amount
    illegal = m.Wf[:, :, m.A == 0]
    assert illegal.min() >= -0.025 and illegal.max() <= -0.015
    assert (np.diagonal(m.Wf, axis1=-2, axis2=-1) == 0).all()
    assert (np.diagonal(m.Wb, axis1=-2, axis2=-1) > 0.9).all()
    m = GoalPlanModel(WORLD, Config())                                        # lowered by 0.25 / 16 +- a quarter of it
    illegal = m.Wf[:, :, m.A == 0]
    assert illegal.min() >= -0.01954 and illegal.max() <= -0.01171


def test_split_messages():
    """Without noise, the forward state keeps to distances: a slot is only where the agent can be by then."""
    cfg = PRESETS["messages"].with_(rec_noise=0.0, inhibition=0.0, iters=3000)
    m = GoalPlanModel(WORLD, cfg, batch=1)
    m.relax()
    D = distances(WORLD.adjacency(), WORLD.start)
    for k in range(WORLD.K):
        assert np.exp(m.zF[0, k, D > k]).sum() < 1e-6
    assert ro.route_planned(m.r, WORLD.adjacency(), WORLD.start, WORLD.desired_places).all()


def test_message_shares():
    """At every place the shares of the slots add up to 1; with one competition per direction, to at most 1."""
    fwd, bwd = np.random.default_rng(0).normal(size=(2, 3, WORLD.K, WORLD.N))
    for form in ("M", "MF", "MB", "MFB"):
        total = np.exp(attention_share(None, None, form, 3.0, 0.01, fwd, bwd)).sum(1)
        assert (total < 1).all() if form == "MFB" else np.allclose(total, 1)


def test_goal_state_carries_over():
    """Changing the goal input does not reset the goal layer: after one iteration it barely moves."""
    m = GoalPlanModel(WORLD, Config(rec_noise=0.0, iters=50), batch=1)
    m.relax()
    before = m.rG
    m.set_goals(WORLD.without_drive())
    m.relax(iters=1)
    assert np.abs(m.rG - before).max() < 0.05


def test_plan_and_walk():
    """The standard model plans a path through both goals of an easy arena, and walks it."""
    out = sim.execute(WORLD, WORLD.K - 1, batch=4)
    goals = WORLD.desired_places
    assert ro.self_avoiding_chain(out["rP"][0], WORLD.adjacency(), WORLD.start, goals).all()
    assert ro.all_reached(out["locs"], goals).all()


def test_readouts():
    """Hand-made plans with known answers."""
    A = WORLD.adjacency()
    rP = np.eye(16)[[[0, 1, 2, 3], [0, 1, 1, 2], [0, 1, 0, 9]]]         # moves on; waits; goes back, then jumps
    assert ro.dwell(rP).tolist() == [1, 2, 1]
    assert ro.goal_slot(rP, 2).tolist() == [2, 3, -1]
    assert np.allclose(ro.path_validity(rP, A), [1, 1, 2 / 3])
    assert ro.self_avoiding_chain(rP, A, 0, [2]).tolist() == [True, False, False]
    assert ro.route_planned(rP, A, 0, [2]).tolist() == [True, True, False]
    assert ro.route_planned(rP, A, 0, [1]).tolist() == [True, True, True]      # the jump comes after the goal
    shifted = np.eye(16)[[[[0, 1, 2, 3]], [[1, 2, 3, 7]], [[2, 3, 6, 5]]]]     # one trial at three times
    assert np.allclose(ro.shift_consistency(shifted), 5 / 6)
    assert ro.first_visit(np.array([[0, 0], [2, 1]]), 2).tolist() == [1, -1]


def test_arenas():
    """The generators are deterministic, and K leaves room for the shortest tour."""
    assert tour_costs(WORLD) == {(2, 8): 6, (8, 2): 6}
    short, long = bench_suite(3), bench_suite(5)
    assert [w.name for w in short] == [w.name for w in long[:3]]
    assert all(min(tour_costs(w).values()) < w.K <= 9 for w in long)


def test_scenarios():
    """Every arena has the requested layout, route length and K, and all its goals can be reached."""
    for factors in (dict(), dict(side=10, tour=(10, 13)), dict(loopiness="rooms", n_goals=3), dict(slack=-2),
                    dict(layout="line"), dict(layout="cluster"), dict(layout="backtrack", tour=(7, 9))):
        for seed in range(3):
            w, (low, high) = scenario(seed, **factors), factors.get("tour", (3, 20))
            layout, slack, steps = factors.get("layout", "fork"), factors.get("slack", 2), simple_tour(w)
            assert (distances(w.adjacency(), w.start)[w.desired_places] >= 2).all()
            assert layout_of(w) == ("line" if layout == "line" else "fork")
            assert low <= w.K - 1 - slack <= high
            assert steps == (-1 if layout == "backtrack" or slack < 0 else w.K - 1 - slack)


def test_rooms_and_corridors():
    """Every place can be reached; no rooms and no loops give a spanning tree; rooms leave more passages open."""
    passages = []
    for share, loops in ((0.0, 0.0), (0.0, 0.7), (0.5, 0.7)):
        w = World("w", 10, 5, 0, [], rooms_and_corridors(10, np.random.default_rng(0), share, 4, loops))
        assert (all_distances(w.adjacency()) >= 0).all()
        passages.append((w.adjacency().sum() - w.N) / 2)
    assert passages[0] == 99 and passages[0] < passages[1] < passages[2]
    for seed in range(200):                                     # crowded: many rooms compete for little space
        w = World("w", 7, 5, 0, [], rooms_and_corridors(7, np.random.default_rng(seed), 0.6, 3, 0.7))
        assert (all_distances(w.adjacency()) >= 0).all()
    w = scenario(0, side=10, tour=(10, 13), detour=(1.4, 9), rooms=dict(open_share=0.4, room=4), placements=50)
    assert route_geometry(w)["detour"] >= 1.4


def test_route_geometry():
    """Known answers: an open field, where the 2 x 2 legs are free, and a winding corridor."""
    w = open_arena(side=4, K=9, start=0, places=(5, 15), values=(1, 1))             # two diagonal legs, 1 + 2 cells
    assert route_geometry(w) == dict(detour=1.0, turns=2, options=np.log2(2 * 6), forced=0.0)
    corridor = np.ones((9, 4))
    for i, j in zip((0, 1, 2, 5, 4, 3, 6, 7), (1, 2, 5, 4, 3, 6, 7, 8)):            # an S through a 3x3 grid
        a = {3: 0, -3: 1, 1: 2, -1: 3}[j - i]
        corridor[i, a] = corridor[j, a ^ 1] = 0
    w = World("s", 3, 9, 0, [Goal(8)], corridor)
    assert route_geometry(w) == dict(detour=2.0, turns=4, options=0.0, forced=1.0)


def test_dataset():
    """The files hold 200 different mazes per size that pass the filters, and the code still produces them."""
    for side in dataset.SIDES:
        rows, worlds = dataset.load(side, as_rows=True), dataset.load(side)
        assert len(rows) == 200 and len({dataset.shape(w) for w in worlds}) == 200
        for row, w in zip(rows, worlds):
            d = distances(w.adjacency(), w.start)
            D = {p: distances(w.adjacency(), p) for p in w.desired_places} | {w.start: d}
            assert (d >= 0).all() and layout_of(w, D) == "fork"
            assert w.K == row["route"] + 3 and row["band"][0] <= row["route"] <= row["band"][1]
        for i in (0, 100):                                      # the first maze of each route length band
            assert simple_tour(worlds[i]) == rows[i]["route"] and rows[i]["detour"] >= 1.4
            if side <= 10:                                      # larger ones take long to generate
                assert dict(dataset.make(side, tuple(rows[i]["band"]), rows[i]["seed"]), id=rows[i]["id"]) == rows[i]


def test_scattered():
    """Rewards lie far apart, the plan is half the tour, and the costs of subsets match a search over orders."""
    for side in dataset.SIDES[:3]:
        for w, row in list(zip(dataset.load(side, "scattered"), dataset.load(side, as_rows=True)))[:20]:
            D, places, costs = all_distances(w.adjacency()), [w.start] + w.desired_places, subset_costs(w)
            assert min(D[p, q] for p in places for q in places if p != q) >= side / 2
            assert costs[frozenset(w.desired_places)] == min(tour_costs(w).values()) == row["tour"]
            assert w.K == round(row["tour"] / 2) + 1 and len(costs) == 2 ** len(w.goals)
    assert spread(open_arena(3, 5, 0, (2, 6), (1, 1))) == dict(gaps=(2 + 2 + 4) / 3 / 4, box=1.0)


def test_collect():
    """A goal that the agent stands on loses its drive, in that trial only; the other goal keeps it."""
    out = sim.execute(WORLD, 6, Config(rec_noise=0.0), batch=1, actions=[1, 2, 3, 7, 11, 10], collect=True)
    near, far = out["rG"][:, 0, [2, 8]].T
    assert near[1] > 0.1 and near[-1] < 0.01 and far[-1] > near[1]


def test_stop_when_done():
    """The walk is the same with and without the early stop, up to the stop."""
    full, short = [sim.execute(WORLD, 8, batch=2, stop_when_done=stop)["locs"] for stop in (False, True)]
    assert len(short) < len(full) and (full[:len(short)] == short).all()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
