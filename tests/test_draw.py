"""Checks of the maze figures. Run: python -m tests.test_draw"""
import matplotlib

matplotlib.use("Agg")                                         # no window
import matplotlib.pyplot as plt
import numpy as np

from gpcore.draw import LineCollection, _ranges, draw_world
from gpcore.world import Goal, open_arena, random_world


def texts(world, size=3.0, **kwargs):
    """Draw at `size` inches and return the non-empty texts of the figure."""
    fig = plt.figure(figsize=(size, size))
    ax = fig.add_axes([0, 0, 1, 1])
    draw_world(ax, world, **kwargs)
    fig.canvas.draw()
    plt.close(fig)
    return [t.get_text() for t in ax.texts if t.get_text()], ax


def test_ranges():
    """Consecutive slots are merged, others are listed."""
    assert _ranges([2, 3, 4, 7]) == "2-4,7" and _ranges([]) == ""


def test_walls():
    """Every inner wall is drawn once, and on the edge that it blocks."""
    w = random_world(0, side=6, K=9)
    _, ax = texts(w)
    drawn = [c for c in ax.collections if isinstance(c, LineCollection) and c.get_zorder() == 2][0].get_segments()
    A = w.adjacency()
    inner_edges = 2 * w.side * (w.side - 1)
    assert len(drawn) == inner_edges - (A.sum() - w.N) / 2    # closed edges = all edges - open edges
    for (x0, y0), (x1, y1) in drawn:
        mid, off = np.array([x0 + x1, y0 + y1]) / 2, np.array([y1 - y0, x1 - x0]) / 2      # off: across the wall
        p, q = (int(round(c[0])) * w.side + int(round(c[1])) for c in (mid - off, mid + off))
        assert A[p, q] == 0


def test_slot_numbers():
    """Waiting and returning are written as ranges and lists, also when the agent covers the place."""
    w = open_arena(4, 7, 0, (2, 8), (0.6, 0.5))
    shown, _ = texts(w, plan=[0, 1, 2, 2, 1, 0, 4])
    assert {"1,4", "2-3", "5", "6", "0.6", "0.5"} <= set(shown)


def test_extreme_input():
    """Rates, heat, a walk, a one-slot plan, an illegal jump, a latent goal and tiny cells all draw."""
    w = random_world(1, side=25, K=9)
    w.goals.append(Goal(3, value=2.0, desired=False))
    rates = np.random.default_rng(0).dirichlet(np.ones(w.N), size=w.K)
    for size in (0.8, 3.0, 12.0):
        texts(w, size, plan=rates, heat=rates.sum(0), walk=[0, 1, 1, 0, 300], values=True)
        texts(w, size, plan=[w.start])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
