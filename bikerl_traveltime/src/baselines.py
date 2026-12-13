"""
baselines.py

Simple policies to compare the learned agents against. Every policy has the
same interface: policy.act(obs) -> action index. The first n_stations entries of
the observation are always the inventory fractions (inventory / capacity).

All policies get the same budget as the agents: at most one move of
MOVE_SIZE bikes per 15-minute step.
"""

import numpy as np

from src import config
from src.env import n_actions, pair_to_action


def effective_fraction(obs, n: int, use_incoming: bool) -> np.ndarray:
    """
    Station fill levels the rules act on. Default: inventory fractions, the
    first n observation entries (unchanged main-study behaviour). With
    use_incoming (travel-time experiment only): inventory plus bikes already on
    their way, the next n entries of the observation.
    """
    frac = np.asarray(obs[:n])
    if use_incoming:
        frac = frac + np.asarray(obs[n: 2 * n])
    return frac


class NoMovePolicy:
    """Never rebalances. The lower bound every learned policy must beat."""

    name = "no_move"

    def act(self, obs) -> int:
        return 0


class RandomPolicy:
    """Picks a uniformly random action (a sanity-check floor)."""

    name = "random"

    def __init__(self, n_stations: int, seed: int = 0):
        self.n_actions = n_actions(n_stations)
        self.rng = np.random.default_rng(seed)

    def act(self, obs) -> int:
        return int(self.rng.integers(self.n_actions))


class ThresholdPolicy:
    """
    Fixed-rule rebalancing: if the fullest station is above `high` and the
    emptiest is below `low`, move bikes from the fullest to the emptiest.
    Otherwise do nothing.
    """

    name = "threshold"

    def __init__(self, n_stations: int, low: float = None, high: float = None,
                 use_incoming: bool = False):
        self.n = n_stations
        self.use_incoming = use_incoming  # travel time: also count bikes on their way
        # Plain Python floats: the observation is float32, and NumPy compares a
        # float32 with a Python float in float32 but with a NumPy float64 in
        # float64. Without this, a station exactly at a cutoff (e.g. 11/20 =
        # 0.55) was treated differently depending on where the cutoff came from.
        self.low = float(config.THRESHOLD_LOW if low is None else low)
        self.high = float(config.THRESHOLD_HIGH if high is None else high)

    def act(self, obs) -> int:
        frac = effective_fraction(obs, self.n, self.use_incoming)
        src = int(np.argmax(frac))
        dst = int(np.argmin(frac))
        if src != dst and frac[src] > self.high and frac[dst] < self.low:
            return pair_to_action(src, dst, self.n)
        return 0


class MoveEveryStepPolicy:
    """
    Fixed-rule rebalancing: every step, move bikes from the fullest to the
    emptiest station.
    """

    name = "move_every_step"

    def __init__(self, n_stations: int, use_incoming: bool = False):
        self.n = n_stations
        self.use_incoming = use_incoming  # travel time: also count bikes on their way

    def act(self, obs) -> int:
        frac = effective_fraction(obs, self.n, self.use_incoming)
        src = int(np.argmax(frac))
        dst = int(np.argmin(frac))
        if src != dst:
            return pair_to_action(src, dst, self.n)
        return 0