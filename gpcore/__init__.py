"""gpcore: numpy implementation of the goal-plan attention model.

world.py     grid arenas, goals, distances, random arena generators
model.py     the model: plan layer, goal layer and the attention coupling
sim.py       drivers: a sequence of goal inputs, or a walk with real actions
readouts.py  analysis of plan states and walks
draw.py      maze figures; import it yourself, since only it needs matplotlib
"""
from . import model, readouts, sim, world
from .model import Config, GoalPlanModel, PRESETS
