# Goal–plan attention model

A hand-wired planning network in which goals are not clamped inputs but a dynamical layer coupled to
the plan. The plan layer is a spacetime attractor (Jensen et al., eLife): `K` slots, one per future
step, each a softmax over places. The goal layer has one unit per place and recruits plan slots
through attention: slots compete for each goal, by one of two mechanisms (below). Nothing is trained. Only numpy is needed, on a CPU (and matplotlib for figures).

```
gpcore/model.py      the model; every model change is made in this one file
gpcore/world.py      grid arenas, goals, distances, random arena generators
gpcore/sim.py        drivers: a sequence of goal inputs, or a walk with real actions
gpcore/readouts.py   analysis of plan states and walks
gpcore/dataset.py    the fixed maze dataset in data/: loading and generation
gpcore/draw.py       maze figures: agent, goals with values, plan across slots, walk (needs matplotlib)
experiments/         one script per question; common.py has the parallel map and the averaging
tests/               test_core.py and test_draw.py (self-contained), compare_original.py (needs the original torch code)
```

The equations are at the top of `gpcore/model.py`, all parameters in its `Config`.

## Use

```python
from gpcore import Config, sim, readouts as ro
from gpcore.world import bench_suite

world = bench_suite(1)[0]                                       # a random maze with two goals
out = sim.execute(world, n_steps=2 * world.K, cfg=Config())     # plan, step, plan again, ...
print(ro.path(out["rP"][0]))                                    # first plan: place per slot, per trial
print(ro.all_reached(out["locs"], world.desired_places))        # did the agent reach both goals?
```

Draw the arena and the first plan:

```python
import matplotlib.pyplot as plt
from gpcore.draw import draw_world

fig, ax = plt.subplots(figsize=(3, 3))
draw_world(ax, world, plan=out["rP"][0][0])                     # rates (K, N) of trial 0, or a list of places
fig.savefig("plan.png", dpi=300)
```

## Two ways to connect goals to the plan

Each goal drives the plan slots, and the slots compete for a share of that drive. What they compete by is a choice:

```python
from gpcore import PRESETS
out = sim.execute(world, n_steps=2 * world.K, cfg=PRESETS["messages"])     # PRESETS["activity"] is the default
```

- `"activity"`: `a[k,i] = softmax_k(15 r[k,i])`. The slot most active at a goal gets it. An early claim supports itself.
- `"messages"`: `a[k,i] = softmax_k(3 log m[k,i])`, where `m` is the forward times the backward message, normalised over
  places. The slot whose neighbours can best connect to the goal gets it. Forward and backward messages are kept in
  separate states, which removes the direct echo between neighbouring slots, but not the indirect one through `a`.

`"messages"` breaks far fewer long plans; its costs are listed under Experiments. `GoalPlanModel.messages()` and `.share()` return
the messages and the shares of the current state.

## Mazes

`data/` holds a fixed set of 200 mazes for each size, 5x5, 7x7 and 10x10 (13x13 and 16x16 are kept in
reserve), one maze per line. Use it for
new experiments, so that results are comparable.

```python
from gpcore.dataset import load
worlds = load(10)                                               # 200 worlds with start, two goals and K
worlds = load(10, "scattered")                                  # the same mazes with rewards all over the maze
rows = load(10, as_rows=True)                                   # the same with generator settings and geometry
```

Every maze has open rooms joined by corridors one place wide, two goals on a fork, and walls that lengthen the
tour by at least 40%. Every size has the same mix of route lengths. `python -m gpcore.dataset` rebuilds the files
exactly; the generator is `rooms_and_corridors` in `gpcore/world.py`, the filters and fields are explained in
`gpcore/dataset.py`.

## Experiments

Run from the repository root (Python 3.10+). The argument is the number of random arenas; with 40, each
takes 10 to 20 minutes on 4 cores. Tables are printed, and per-trial rows go to `results/` (not tracked).

```
python -m experiments.exp1_belt 40          # does the plan survive the agent's own movement?
python -m experiments.exp2_value_order 40   # does value decide the order of goals, or which is kept?
python -m experiments.exp3_feedback 40      # what does plan -> goal feedback add?
```

Experiments 4 to 18 ask whether those answers depend on the environment. `scenarios.py` samples mazes with a
controlled size, openness, route length, number and layout of goals, and number of spare slots; every goal can
be reached and, unless a cell says otherwise, goals lie on a fork. One parameter set is used throughout.

```
python -m experiments.scenarios                 # the 21 cells, and how many draws the filters rejected
python -m experiments.exp4_scenarios 40         # plan and walk in every cell, with ablations (about 1 hour)
python -m experiments.exp5_value_scenarios 40   # value against geometry, with enough and with too few slots
python -m experiments.exp6_feedback_scenarios 60   # does feedback keep the goals, or only the plan?
python -m experiments.exp7_winding 40           # when space dictates the route: rooms joined by corridors
python -m experiments.exp8_dataset              # plan and walk on the whole dataset, by maze size
python -m experiments.exp5_value_scenarios 30 winding      # 5 and 6 take "winding" to run on the dataset
python -m experiments.exp9_message_floor        # does size break a plan, or a constant in the weights? (1 hour)
python -m experiments.exp10_inhibition          # by how much should the weights be lowered?
python -m experiments.exp11_subsets             # scattered rewards, too few slots: which subset is planned?
python -m experiments.exp12_breaks              # why long plans break, and a competition that prevents it (1 hour)
python -m experiments.exp13_directions          # compete by forward and backward messages together or apart? (40 min)
python -m experiments.exp14_mechanism           # inside both mechanisms: who holds a reward, and what happens to wrong claims
python -m experiments.exp15_attention           # variants of the attention step: query, key, similarity, normalisation (45 min)
python -m experiments.exp16_phase               # which attention parameters work: a formula and phase diagrams (15 min)
python -m experiments.exp17_choice              # does settled attention prefer good plans, or keep what formed? (3 min)
python -m experiments.exp18_information         # can slots know in time how far apart goals are, and would it help? (5 min)
python -m experiments.mechanism_figures         # its figures (needs matplotlib)
python -m experiments.figures                   # figures from the saved rows (needs matplotlib)
```

Every slot-to-slot weight is lowered a little. In the original attractor the amount is about 0.02 for any maze, and
experiment 9 found that this alone breaks plans in mazes of 10x10 and larger: a message from less than 2% of a slot's
activity is lost, and at the start each of N places holds only 1/N. Since experiment 10 the default is
`Config(inhibition=0.25)`, i.e. 0.25 / N. `inhibition=None` gives the original amount; the presets `elife` and `sep15`
and experiments 4 to 9 keep it, so that their results can be reproduced.

On scattered rewards most long plans of the standard model break: slots claim rewards within about 100 iterations, before
messages have told them how far apart these are, and an active slot then keeps its claim. In `PRESETS["messages"]` slots compete
by the messages from their neighbours instead of by their own activity, and forward and backward messages are kept in
separate states. Broken plans drop from 0.93 to 0.08 on 10x10 with more value collected, but on the two-goal task of
10x10 mazes the second goal is dropped more often, and very short plans on 5x5 get slightly worse (experiment 12). It is
an option, not the default. Experiments 12 and 13 call it M3.

A sweep that is interrupted resumes from `results/<name>.jsonl`; delete that file after changing the model.

## Tests

```
python -m tests.test_core
python -m tests.test_draw
REF_DIR=/path/to/original python -m tests.compare_original
```
