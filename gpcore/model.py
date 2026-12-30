"""The goal-plan attention model (the only model file: change the model here, in place).

Shapes: B noise realisations, K plan slots, N places. z = log-rate, r = exp(z).

Plan layer, a spacetime attractor (Jensen et al., eLife): slot k says where the agent is k steps
ahead, slot 0 is clamped to the current place. Each iteration computes the input
    dz[k,i] =  clamp[i]                              slot 0 only
             + log sum_j Wf[k-1][i,j] r[k-1,j]       forward message from the previous slot
             + log sum_j Wb[k][i,j]   r[k+1,j]       backward message from the next slot
             + log r[k+1,i]                          shift, only briefly after a real move
             + log a[k,i] + log(wGP_i rG_i)          goal -> plan: attention share x goal rate
and then integrates and normalises within the slot, against a constant null option:
    z <- (1 - 1/tau) z + (dz + noise) / tau
    z <- clip(z - log(sum_i e^z[k,i] + e^null), -100, 0)

How a goal reaches the plan: the share a[k,i] says how much of the drive of goal i goes to slot k. There are two
mechanisms, chosen by a preset. F[k,i] and B[k,i] are the forward and backward message above, before the log.
    PRESETS["activity"]  (the default)   a[k,i] = softmax_k( 15 r[k,i] )
        The slot that is most active at a goal gets it. The drive raises r and r raises the share, so an early
        claim supports itself, even if the slots around it cannot connect to it.
    PRESETS["messages"]  (also "M3")     a[k,i] = softmax_k( 3 log m[k,i] ),   m[k,i] = F[k,i] B[k,i] / sum_j F[k,j] B[k,j]
        The slot whose neighbours can best connect to a goal gets it. The slot's own drive is not part of m. Slot 0
        uses the clamp as F, the last slot has B = 1. This needs `split_messages`, and weights lowered by 0.02 / N.

With `split_messages` every slot keeps two more states, zF and zB: like z, with the same goal drive, but without the
backward and the forward message respectively. F is then read from exp(zF) and B from exp(zB). Otherwise both are read
from r, which contains what the receiver has just sent, so neighbouring slots echo each other. This removes only the
direct echo: zF and zB still contain the share a, which depends on both messages, so an indirect path remains.

Goal layer, one unit per place, with the same integration and normalisation and the input
    dzG_i = ext_i + feedback_i,   ext_i = drive_gain * value_i at desired goals, 0 elsewhere
    feedback_i = 0 ("none") | sum_k wPG_i r[k,i] ("linear") | log(sum_k wPG_i r[k,i] + 1e-3) ("log")

Within one iteration the plan reads the previous goal state, then the goal layer reads the new plan.
"""
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

Z_MIN = -100.0            # lowest log-rate a unit can have
R_MIN = np.exp(Z_MIN)     # the same floor as a rate, applied inside every log


@dataclass
class Config:
    """All model parameters. The defaults are the standard operating point (form B, beta 15)."""
    # plan layer
    tau: float = 50.0                   # integration time constant, in iterations
    iters: int = 1200                   # iterations per relaxation
    rec_noise: float = 0.1              # s.d. of the noise added to every input
    adj_noise: float = 0.01             # width of the noise on the slot-to-slot weights; read only if inhibition is None
    inhibition: Optional[float] = 0.25  # c: lower all weights by about c / N; None = by about 0.02, as originally
    shift_time: float = 2.0             # the shift input lasts shift_time * tau iterations after a move
    beta: float = 9.0                   # inverse temperature of the location clamp (and reward input)
    null_plan: Optional[float] = -2.0   # logit of the "no place" option of a slot; None = no such option
    fwd_self: Optional[float] = 0.0     # forward weight from a place to itself; None = same as a legal move
    # goal -> plan attention; PRESETS["activity"] and PRESETS["messages"] set these together
    goal_layer: bool = True             # False = reference model with a clamped reward input instead
    split_messages: bool = False        # keep forward and backward messages apart, see the top of the file
    attention_form: str = "B"           # one of the forms in `attention_share`
    attention_beta: float = 15.0        # sharpness of the competition between slots
    attention_eps: float = 1e-2         # floor of the share (forms D, E, Ep, E2)
    # goal layer
    drive_gain: float = 10.0            # external input per unit of value, in nats
    null_goal: Optional[float] = -4.0   # logit of the "no goal" option
    plan_feedback: str = "none"         # plan -> goal input: none | linear | log
    certainty_baseline: float = 0.05    # wPG wherever a goal does not set its own certainty
    goal_init: str = "fixed_point"      # start at the equilibrium under ext, or "dynamic" = uniform

    def __post_init__(self):
        """Reject combinations that have no meaning, before anything runs."""
        if self.plan_feedback not in ("none", "linear", "log"):
            raise ValueError(f"unknown plan_feedback {self.plan_feedback!r}")
        if self.goal_init not in ("fixed_point", "dynamic"):
            raise ValueError(f"unknown goal_init {self.goal_init!r}")
        if self.goal_layer and self.goal_init == "fixed_point" and self.plan_feedback != "none":
            raise ValueError("the goal fixed point ignores the plan: use goal_init='dynamic' with feedback")

    def with_(self, **changes):
        """A copy with some parameters changed."""
        return replace(self, **changes)


PRESETS = {
    "activity": Config(),                                          # slots compete by their own activity: the default
    "messages": Config(attention_form="M", attention_beta=3.0, split_messages=True, inhibition=0.02),  # by their neighbours' messages
    "Ep5": Config(attention_form="Ep", attention_beta=5.0),        # share also weighted by the goal rate
    "A": Config(attention_form="A", attention_beta=1.0),           # plain share, no sharpening
    "P5": Config(attention_form="P", attention_beta=5.0),          # power-law share
    "sep15": Config(attention_form="A", attention_beta=1.0, drive_gain=5.0, fwd_self=None, inhibition=None,
                    plan_feedback="linear", goal_init="dynamic"),  # plain share with live feedback
    "elife": Config(goal_layer=False, null_plan=None, fwd_self=None, inhibition=None, iters=400),  # reference attractor
}
PRESETS |= {"B15": PRESETS["activity"], "M3": PRESETS["messages"]}  # the names used in the experiments


def logsumexp(x, axis):
    """log(sum(exp(x))) along `axis` (kept as size 1); subtracting the maximum avoids overflow."""
    top = x.max(axis=axis, keepdims=True)
    return top + np.log(np.exp(x - top).sum(axis=axis, keepdims=True))


def safe_log(r):
    """log of a rate, floored so that an empty or slightly negative input gives Z_MIN."""
    return np.log(np.maximum(R_MIN, r))


def attention_share(z, zG, form, beta, eps, fwd=None, bwd=None):
    """log a[k,i]: how much of place i belongs to slot k, normalised over slots.

    z: (B, K, N) plan log-rates; zG: (B, N) goal log-rates. Before normalising, a is
      A : rP                 B : exp(beta rP)              P  : rP^beta             D : rP^beta + eps
      E : (rP rG)^beta + eps^beta      Ep : rP^beta rG + eps^beta      E2 : (rP rG + eps)^beta
      M : exp(message)^beta, where message = fwd + bwd (each (B, K, N)) is the input that a slot gets from its
          neighbours (slot 0: from the clamp). A slot then wins a place because the slots before and after it can
          connect there, and not because it is already active there; a claim that cannot be connected is given up.
      MF, MB : as M, with the forward or the backward message alone.
      MFB : the shares of MF and MB multiplied. If the two directions favour different slots at a place, the
          shares there add up to less than 1, and the goal drives the plan less.
    """
    if form in ("M", "MF", "MB", "MFB"):
        log_a = 0.0
        for message in {"M": (fwd + bwd,), "MF": (fwd,), "MB": (bwd,), "MFB": (fwd, bwd)}[form]:
            x = beta * (message - logsumexp(message, -1))     # normalised over places: an end slot has one neighbour
            log_a = log_a + x - logsumexp(x, axis=-2)
        return log_a
    g, log_eps = zG[:, None, :], np.log(eps)                  # g: (B, 1, N), the same for every slot
    if form == "A":
        x = z
    elif form == "B":
        x = beta * np.exp(z)                                  # softmax of the rate, not of the log-rate
    elif form == "P":
        x = beta * z
    elif form == "D":
        x = np.logaddexp(beta * z, log_eps)
    elif form == "E":
        x = np.logaddexp(beta * (z + g), beta * log_eps)
    elif form == "Ep":
        x = np.logaddexp(beta * z + g, beta * log_eps)
    elif form == "E2":
        x = beta * np.logaddexp(z + g, log_eps)
    else:
        raise ValueError(f"unknown attention form {form!r}")
    return x - logsumexp(x, axis=-2)                          # shares of one place sum to 1 over slots


class GoalPlanModel:
    """B independent noise realisations of the model in one world.

    State: z, r (B, K, N) plan; zG, rG (B, N) goal; loc (B,) current place.
    """

    def __init__(self, world, cfg=None, batch=16, seed=0, randn=None):
        self.world, self.cfg = world, cfg or Config()
        self.B, self.K, self.N = batch, world.K, world.N
        self.rng = np.random.default_rng(seed)
        self.randn = randn or self.rng.standard_normal        # replaceable, so a test can replay noise
        self.A = world.adjacency()                            # (N, N), 1 = one legal step, incl. staying
        self.set_goals(world)
        self.reset()

    # ---------------------------------------------------------------- set-up
    def set_goals(self, world):
        """Read the goal inputs from `world`. The state is kept, so goals can change mid-run."""
        c = self.cfg
        self.ext = np.zeros(self.N)                           # external drive of the goal layer
        self.wPG = np.full(self.N, c.certainty_baseline)      # plan -> goal weight ("certainty")
        wGP = np.ones(self.N)                                 # goal -> plan weight ("recruit")
        reward = np.full(self.N, world.nogoal_value)          # only used by the reference model
        for g in world.goals:
            wGP[g.place] = g.recruit
            if g.certainty is not None:
                self.wPG[g.place] = g.certainty
            if g.desired:                                     # a latent goal gets no external drive
                self.ext[g.place] = c.drive_gain * g.value
                reward[g.place] = g.value
        self.log_wGP = np.log(wGP)
        self.reward_input = c.beta * reward - logsumexp(c.beta * reward, -1)     # log-softmax over places

    def reset(self):
        """Draw new weights and return to the uniform state at the start place."""
        c, B, K, N = self.cfg, self.B, self.K, self.N
        # every weight is lowered a little, so that an illegal move ends up below zero
        u = self.rng.random((2, B, K - 1, N, N))
        if c.inhibition is None:
            noise = (u - 2.0) * c.adj_noise - 5e-3            # by 0.015 to 0.025
        else:                                                 # by c / N, plus or minus a quarter of it. A uniform
            noise = (0.5 * u - 1.25) * c.inhibition / N       # slot sends 1 / N per open neighbour: c < 1 keeps that
        self.Wf = self.A + noise[0]                           # Wf[b,k][i,j]: slot k at j -> slot k+1 at i
        self.Wb = self.A.T + noise[1]                         # Wb[b,k][i,j]: slot k+1 at j -> slot k at i
        if c.fwd_self is not None:                            # 0: sitting still earns no forward support
            self.Wf[:, :, np.arange(N), np.arange(N)] = c.fwd_self
        self.z = np.full((B, K, N), -np.log(N))               # every slot uniform over places
        self.zG = np.full((B, N), -np.log(N))                 # goal layer uniform over places
        self.zF, self.zB = self.z, self.z                     # used with split_messages only
        self.r, self.rG = np.exp(self.z), np.exp(self.zG)
        self.loc = np.full(B, self.world.start)
        self.n_moves = 0                                      # real actions taken so far
        self.fresh = True                                     # no relaxation has run since the reset

    # ---------------------------------------------------------------- dynamics
    def constant_input(self):
        """Input (B, K, N) that does not change during a relaxation: the current place, clamped on slot 0."""
        clamp = np.zeros((self.B, self.N))
        clamp[np.arange(self.B), self.loc] = 20.0 * self.cfg.beta                # strong enough to fix slot 0
        inp = np.zeros((self.B, self.K, self.N))
        inp[:, 0] = clamp - logsumexp(clamp, -1)
        if not self.cfg.goal_layer:
            inp[:, 1:] = self.reward_input                    # reference model: reward on future slots
        return inp

    def relax(self, iters=None):
        """Run one relaxation at the current place, starting from the current state."""
        c = self.cfg
        inp = self.constant_input()
        n_shift = int(c.tau * c.shift_time) if self.n_moves else 0
        for it in range(c.iters if iters is None else iters):
            self._plan_step(inp, shift=it < n_shift)
            if c.goal_layer:
                if self.fresh and c.goal_init == "fixed_point":
                    self.zG = self._goal_fixed_point()        # full goal contrast from the first iteration
                self._goal_step()
            self.fresh = False

    def messages(self):
        """The forward and backward messages (log F, log B), each (B, K, N), that the current state sends."""
        r = self.r
        rF, rB = (np.exp(self.zF), np.exp(self.zB)) if self.cfg.split_messages else (r, r)
        fwd, bwd = np.zeros(r.shape), np.zeros(r.shape)       # an end slot lacks one neighbour: 0, not log 0
        fwd[:, 1:] = safe_log((self.Wf @ rF[:, :-1, :, None])[..., 0])           # slot k-1 -> slot k
        bwd[:, :-1] = safe_log((self.Wb @ rB[:, 1:, :, None])[..., 0])           # slot k+1 -> slot k
        return fwd, bwd

    def share(self, inp, fwd, bwd):
        """log a[k,i] in the current state; `inp` is the constant input, the clamp of slot 0."""
        c = self.cfg
        return attention_share(self.z, self.zG, c.attention_form, c.attention_beta, c.attention_eps,
                               inp + fwd, bwd + inp * (c.attention_form != "M"))         # M: count the clamp once

    def _plan_step(self, inp, shift):
        """One iteration of the plan layer; see the equations at the top of the file."""
        c, (fwd, bwd) = self.cfg, self.messages()
        dz = inp + c.rec_noise * self.randn(self.r.shape)     # all input except the messages
        if c.goal_layer:
            dz = dz + self.share(inp, fwd, bwd) + (self.log_wGP + self.zG)[:, None, :]    # log(a * wGP * rG)

        def update(z, messages):
            """New value of z, zF or zB, given its messages; after a move, slot k also takes over slot k + 1."""
            total = dz + messages
            if shift:
                total[:, :-1] += safe_log(np.exp(z[:, 1:]))
            return self._integrate(z, total, c.null_plan)

        if c.split_messages:
            self.zF, self.zB = update(self.zF, fwd), update(self.zB, bwd)
        self.z = update(self.z, fwd + bwd)
        self.r = np.exp(self.z)

    def _goal_step(self):
        """One iteration of the goal layer; `occupancy` is how much the plan visits each place."""
        c = self.cfg
        occupancy = self.wPG * self.r.sum(-2)                 # (B, N), summed over slots
        feedback = {"none": 0.0, "linear": occupancy, "log": np.log(occupancy + 1e-3)}[c.plan_feedback]
        noise = c.rec_noise * self.randn(self.zG.shape)
        self.zG = self._integrate(self.zG, feedback + self.ext + noise, c.null_goal)
        self.rG = np.exp(self.zG)

    def _integrate(self, z, dz, null):
        """Leaky integration, then a softmax over places in which the null option takes a share."""
        z = (1 - 1 / self.cfg.tau) * z + dz / self.cfg.tau
        total = logsumexp(z, -1)
        if null is not None:
            total = np.logaddexp(total, null)
        return np.clip(z - total, Z_MIN, 0.0)

    def _goal_fixed_point(self):
        """Noise-free equilibrium (B, N) of the goal layer under `ext` alone.

        At equilibrium z = ext - tau L, where L = logaddexp(logsumexp(ext) - c, null) is the
        normaliser and c = (tau - 1) L. c - (tau - 1) L(c) increases with c: solve by bisection.
        """
        tau, null = self.cfg.tau, self.cfg.null_goal
        total, lo, hi = logsumexp(self.ext, -1), -50.0, 50.0
        for _ in range(100):                                  # 100 halvings: down to float precision
            c = 0.5 * (lo + hi)
            L = total - c if null is None else np.logaddexp(total - c, null)
            lo, hi = np.where(c < (tau - 1) * L, c, lo), np.where(c < (tau - 1) * L, hi, c)
        z = np.clip(self.ext - c * tau / (tau - 1), Z_MIN, 0.0)
        return np.tile(z, (self.B, 1))

    # ---------------------------------------------------------------- acting
    def move(self, action=None):
        """Take one real step, to place `action` or to the plan's own choice. The plan is kept."""
        legal = self.A[self.loc]                              # (B, N) places reachable in one step
        if action is None:                                    # the most active reachable place in slot 1
            action = ((self.r[:, 1] + 1e-20) * legal).argmax(-1)
        action = np.broadcast_to(action, (self.B,)).copy()
        if not (legal[np.arange(self.B), action] > 0).all():
            raise ValueError(f"place {action} is not one step away from {self.loc}")
        self.loc = action
        self.n_moves += 1
        return action
