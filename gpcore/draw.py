"""Maze figures: walls, the agent, goals with their values, a plan across slots, a walk (needs matplotlib).

    agent   solid black disc                     goal    orange ring, thicker = more valuable
    plan    blue dots joined by a line, numbered by slot; hollow = the slot is mostly undecided
    walk    grey line from a small square, the start

The marks nest, so none hides another: a slot dot or the agent fits inside a goal ring, and values are
written in cell corners, which no path crosses. Sizes follow the cell size of the axes, with a lower limit
in points; small cells have no room for slot numbers, so only the slot at each goal is written (#12).
Orientation is that of the original figures: a place's row runs to the right, its column runs up.
"""
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Annulus, Circle, FancyBboxPatch, Rectangle

INK, GRID, GOAL, WALK = "#14171c", "#e3e6ea", "#d9480f", "#8a929c"       # walls and agent, cell lines, goal, walk
SLOTS = LinearSegmentedColormap.from_list("slots", ["#2a3a94", "#1f86b0"])  # near slots dark, far slots light
HEAT = LinearSegmentedColormap.from_list("heat", ["#ffffff", "#a9b4c2"])    # background activity, 0 to 1
R_AGENT, R_GOAL, R_SLOT = 0.21, 0.38, 0.17        # radii in cells; the ring grows inwards, to 0.24 at most
SMALL, NUMBERED = 10.0, 24.0                      # cell sizes in points: enlarge marks below, number slots above


def draw_world(ax, world, loc=None, plan=None, walk=None, heat=None, value_max=1.0, values=None):
    """Draw `world` on `ax`; give the axes its final size first, because line widths and text depend on it.

    loc: place of the agent (default: the start; the end of the walk if there is one).
    plan: places (K,) or rates (K, N) of one trial, slot 0 = the current place. With rates, each slot is drawn
      at its most active place, hollow if that rate is below 0.5. A dashed line marks an illegal step.
    walk: places visited so far (T,).    heat: activity (N,) between 0 and 1, shown behind everything.
    value_max: the goal value drawn as the thickest ring; keep it the same across figures to compare them.
    values: write the goal values? Default: only if they differ and the cells have room."""
    box = ax.get_window_extent()
    cell = min(box.width, box.height) / ax.figure.dpi * 72 / world.side      # cell size in points
    grow = max(1.0, SMALL / cell)                                            # keeps marks visible in tiny cells
    _maze(ax, world, cell, heat)
    if walk is not None:
        walk = np.asarray(walk)
        _path(ax, world, walk, [WALK] * len(walk), max(1.0, 0.07 * cell), zorder=3)
        x, y = _xy(walk[0], world.side)
        ax.add_patch(Rectangle((x - 0.11 * grow, y - 0.11 * grow), 0.22 * grow, 0.22 * grow, fc="w", ec=WALK,
                               lw=max(0.8, 0.05 * cell), zorder=3.5))
    if loc is None:
        loc = world.start if walk is None else walk[-1]
    if values is None:
        values = cell >= 14 and len({g.value for g in world.goals}) > 1
    slots_here, busy = "", set()                                 # places on the plan, which text should avoid
    if plan is not None:
        slots_here, busy = _plan(ax, world, np.asarray(plan), loc, cell, grow)
    for g in world.goals:
        _goal(ax, g, world.side, cell, grow, value_max, values, busy)
    _agent(ax, loc, world.side, cell, grow, slots_here)


def legend_handles(plan=True, walk=False):
    """Handles for fig.legend or ax.legend, for figures without room for direct labels."""
    dot = dict(ls="", mec="none", ms=7)
    handles = [Line2D([], [], marker="o", mfc=INK, label="agent", **dot),
               Line2D([], [], ls="", marker="o", mfc="none", mec=GOAL, mew=2, ms=8,
                      label="goal (thicker = higher value)")]
    if plan:
        handles.append(Line2D([], [], color=SLOTS(0.5), marker="o", ms=5, lw=1.6, label="plan"))
    if walk:
        handles.append(Line2D([], [], color=WALK, lw=1.6, label="path walked"))
    return handles


# -------------------------------------------------------------------- parts
def _xy(place, side):
    """Centre of a cell: row -> x, column -> y."""
    return np.array(divmod(int(place), side), dtype=float)


def _maze(ax, world, cell, heat):
    """Background, thin cell lines, walls and the outer border."""
    L = world.side
    if heat is not None:
        ax.imshow(np.asarray(heat).reshape(L, L).T, cmap=HEAT, vmin=0, vmax=1, origin="lower", zorder=0)
    inner = np.arange(L - 1) + 0.5
    grid = [[(x, -0.5), (x, L - 0.5)] for x in inner] + [[(-0.5, y), (L - 0.5, y)] for y in inner]
    ax.add_collection(LineCollection(grid, colors=GRID, linewidths=min(0.8, 0.04 * cell), zorder=1))
    walls = []
    for i, a in zip(*np.nonzero(world.walls[:, [0, 2]])):        # only the +x and +y walls: each one is listed twice
        (x, y), across = _xy(i, L), a == 0
        if (x if across else y) < L - 1:                         # the border is drawn below
            other_end = (x + 0.5, y - 0.5) if across else (x - 0.5, y + 0.5)
            walls.append([other_end, (x + 0.5, y + 0.5)])
    width = np.clip(0.09 * cell, 0.9, 4.0)
    ax.add_collection(LineCollection(walls, colors=INK, linewidths=width, capstyle="round", zorder=2))
    ax.add_patch(Rectangle((-0.5, -0.5), L, L, fill=False, ec=INK, lw=width, zorder=2, clip_on=False))
    ax.set(xlim=(-0.5, L - 0.5), ylim=(-0.5, L - 0.5), xticks=[], yticks=[], aspect="equal")
    ax.set_frame_on(False)


def _goal(ax, goal, side, cell, grow, value_max, write_value, busy):
    """A ring whose thickness is the value; pale if the goal is latent (known, not driven)."""
    xy, share = _xy(goal.place, side), np.clip(goal.value / value_max, 0, 1)
    ax.add_patch(Annulus(xy, R_GOAL * grow, (0.04 + 0.10 * share) * grow, fc=GOAL, ec="none",
                         alpha=1.0 if goal.desired else 0.4, zorder=4))
    if write_value:                                              # top right corner, or beyond it in small cells
        _corner_text(ax, xy, 1, f"{goal.value:.2g}", GOAL, cell, side, busy)


def _corner_text(ax, xy, up, text, color, cell, side, busy):
    """Bold text in the top (up = 1) or bottom (-1) right corner of a cell.

    In small cells it does not fit and goes into the next column, right or left, whichever is inside the maze
    and has fewer `busy` places (where the path runs)."""
    x, y = xy
    if cell >= 34:
        at, ha = (x + 0.44, y + 0.38 * up), "right"
    else:
        crowd = {s: sum((x + s * d) * side + y + e in busy for d in (1, 2) for e in (0, up)) for s in (1, -1)}
        s = -1 if x == side - 1 or (crowd[-1] < crowd[1] and x > 1) else 1
        at, ha = (x + 0.47 * s, y + 0.41 * up), "left" if s == 1 else "right"
    style = dict(ha=ha, va="center", fontsize=np.clip(0.17 * cell, 6, 9), fontweight="bold")
    halo = [pe.withStroke(linewidth=2, foreground="w")]          # a separate white copy, below all the letters
    ax.text(*at, text, color="w", zorder=7.9, path_effects=halo, **style)
    ax.text(*at, text, color=color, zorder=8, **style)


def _agent(ax, loc, side, cell, grow, text):
    """A disc with a thin white edge; `text` lists the slots in which the plan is back at this place."""
    xy = _xy(loc, side)
    ax.add_patch(Circle(xy, R_AGENT * grow, fc=INK, ec="w", lw=min(1.0, 0.05 * cell), zorder=7))
    if text and cell >= NUMBERED:
        _slot_text(ax, xy, text, cell, "w")


def _slot_text(ax, xy, text, cell, color):
    """Slot numbers centred in a dot; smaller if there are several."""
    size = np.clip(0.2 * cell, 5, 9) * (1 if len(text) < 3 else 0.8)
    ax.text(*xy, text, ha="center", va="center_baseline", fontsize=size, color=color, zorder=9)


def _path(ax, world, places, colors, width, zorder):
    """Join consecutive places. Steps over the same edge get parallel lanes; illegal steps are dashed."""
    A, steps = world.adjacency(), [(int(p), int(q)) for p, q in zip(places[:-1], places[1:])]
    edges, used = [tuple(sorted(s)) for s in steps], {}
    for (p, q), edge, color in zip(steps, edges, colors[1:]):
        if p == q:                                               # the path waits here
            continue
        used[edge] = lane = used.get(edge, -1) + 1               # how often this edge was used before
        a, b = _xy(edge[0], world.side), _xy(edge[1], world.side)
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)     # same side for both directions
        shift = 0.13 * (lane - (edges.count(edge) - 1) / 2) * normal
        line = np.array([_xy(p, world.side), _xy(q, world.side)]) + shift
        ax.plot(*line.T, color=color, lw=width, ls="-" if A[p, q] else (0, (2, 1.5)), zorder=zorder,
                solid_capstyle="round", dash_capstyle="butt")


def _plan(ax, world, plan, loc, cell, grow):
    """The plan's line and one dot per place, numbered by slot.

    Returns the later slots at the agent's place, as text, and the set of places on the plan."""
    sure = np.ones(len(plan), bool) if plan.ndim == 1 else plan.max(-1) >= 0.5
    places = plan if plan.ndim == 1 else plan.argmax(-1)
    K = len(places)
    colors, numbered = [SLOTS(k / max(K - 1, 1)) for k in range(K)], cell >= NUMBERED
    _path(ax, world, places, colors, max(1.2, 0.08 * cell), zorder=5)
    at = {}                                                      # place -> its slots, in order
    for k, p in enumerate(places):
        at.setdefault(int(p), []).append(k)
    for p, slots in at.items():
        if p == int(loc):                                        # the agent's disc covers this place
            continue
        xy, text, color = _xy(p, world.side), _ranges(slots), colors[slots[0]]
        r = R_SLOT if numbered else 0.13 * grow
        half = 0.045 * max(0, len(text) - 2) if numbered else 0  # half the extra width a longer text needs
        filled = sure[slots].any()
        shape = dict(fc=color if filled else "w", ec=color, lw=max(0.7, 0.03 * cell), zorder=6)
        ax.add_patch(FancyBboxPatch(xy - [half, 0], 2 * half, 0, boxstyle=f"round,pad={r},rounding_size={r}", **shape)
                     if half else Circle(xy, r, **shape))
        if numbered:
            _slot_text(ax, xy, text, cell, "w" if filled else color)
        elif p in [g.place for g in world.goals]:                # the order of the goals stays readable
            _corner_text(ax, xy, -1, "#" + text, color, cell, world.side, at)
    return _ranges(at.get(int(loc), [])[1:]), set(at)


def _ranges(slots):
    """Slot numbers as short text: [2, 3, 4, 7] -> '2-4,7'."""
    runs = []
    for k in slots:
        if runs and k == runs[-1][1] + 1:
            runs[-1][1] = k
        else:
            runs.append([k, k])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)
