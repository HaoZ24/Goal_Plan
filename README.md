# Goal–plan attention model

A hand-wired planning network in which goals are not clamped inputs but a dynamical layer coupled to
the plan. The plan layer is a spacetime attractor (Jensen et al., eLife): `K` slots, one per future
step, each a softmax over places. The goal layer has one unit per place and recruits plan slots
through attention: slots compete for each goal. Nothing is trained. Only numpy is needed, on a CPU.

```
gpcore/model.py      the model; every model change is made in this one file
gpcore/world.py      grid arenas, goals, distances, random arena generators
gpcore/sim.py        drivers: a sequence of goal inputs, or a walk with real actions
gpcore/readouts.py   analysis of plan states and walks
experiments/         one script per question; common.py has the parallel map and the averaging
tests/               test_core.py (self-contained), compare_original.py (needs the original torch code)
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

## Experiments

Run from the repository root (Python 3.10+). The argument is the number of random arenas; with 40, each
takes 10 to 20 minutes on 4 cores. Tables are printed, and per-trial rows go to `results/` (not tracked).

```
python -m experiments.exp1_belt 40          # does the plan survive the agent's own movement?
python -m experiments.exp2_value_order 40   # does value decide the order of goals, or which is kept?
python -m experiments.exp3_feedback 40      # what does plan -> goal feedback add?
```

## Tests

```
python -m tests.test_core
REF_DIR=/path/to/original python -m tests.compare_original
```
