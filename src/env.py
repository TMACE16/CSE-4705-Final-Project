"""
env.py

Gymnasium environment that replays one real day of Citi Bike demand against a
simulated station inventory, and lets an agent rebalance bikes between stations.

One episode = one day = 96 steps of 15 minutes.

At each step:
    1. The agent's action is applied (move up to MOVE_SIZE bikes from one
       station to another, or do nothing).
    2. The bin's real departures are replayed first. A departure from an empty
       station is an unmet pickup.
    3. The bin's real arrivals are replayed next. An arrival at a full station
       is an unmet return.
    4. Reward = -(unmet pickups + unmet returns + MOVE_PENALTY * bikes moved)
                / REWARD_SCALE

Blocked riders vanish (they do not retry or go elsewhere). Trips that cross the
edge of the chosen station subset create or remove bikes from the simulated
system; inventory is reset to 50% of capacity at the start of every day, which
limits the drift. Both effects are simplifications to state in the report.

Observation = inventory fraction per station, followed by any of these groups:
    time     sin/cos of time of day and a day-of-week one-hot        (9 values)
    weather  scaled weather columns
    flow     expected net flow per station over the next hour / capacity
             (a training-days-only average, so it never uses validation or
             test demand)

Action encoding (n = number of stations), two modes with identical dynamics:
    "pairs"  0 = do nothing; 1 .. n*(n-1) = move bikes from `src` to `dst`
             (use action_to_pair / pair_to_action to convert)
    "ranked" 0 = do nothing; 1 .. K*K = move bikes from the i-th FULLEST station
             to the j-th EMPTIEST station, action = 1 + i*K + j. The meaning of
             an action depends on the current inventory, but the action space
             has only 1 + K*K entries however many stations there are.
"""

import datetime as _dt

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src import config

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}


# ----------------------------------------------------------------------------
# Action encoding helpers
# ----------------------------------------------------------------------------
def n_actions(n_stations: int) -> int:
    """Number of discrete actions: one no-op plus every ordered station pair."""
    return n_stations * (n_stations - 1) + 1


def action_to_pair(action: int, n_stations: int):
    """Return (src, dst) for an action, or None for the no-op."""
    if action == 0:
        return None
    a = action - 1
    src = a // (n_stations - 1)
    r = a % (n_stations - 1)
    dst = r if r < src else r + 1
    return int(src), int(dst)


def pair_to_action(src: int, dst: int, n_stations: int) -> int:
    """Inverse of action_to_pair (src and dst must differ)."""
    r = dst if dst < src else dst - 1
    return 1 + src * (n_stations - 1) + r


# ----------------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------------
def _engineer_weather(weather: np.ndarray, names) -> np.ndarray:
    """Scale raw weather columns into roughly [-1, 1] features."""
    cols = []
    for j, name in enumerate(names):
        v = weather[..., j].astype(np.float64)
        if name == "temp":
            cols.append((v - 15.0) / 15.0)
        elif name == "rhum":
            cols.append(v / 100.0)
        elif name == "prcp":
            cols.append(np.clip(v, 0, 20) / 10.0)
        elif name == "wspd":
            cols.append(np.clip(v, 0, 60) / 30.0)
        elif name == "cldc":
            cols.append(v / 8.0)
        elif name == "coco":
            cols.append(v / 27.0)
        elif name == "wdir":  # circular quantity -> sin and cos
            cols.append(np.sin(np.radians(v)))
            cols.append(np.cos(np.radians(v)))
        else:
            raise ValueError(f"No scaling rule for weather feature {name!r}")
    return np.stack(cols, axis=-1).astype(np.float32)


def _time_features(day_dates, n_bins: int) -> np.ndarray:
    """Per day and bin: sin/cos of time of day plus one-hot day of week -> [D, B, 9]."""
    n_days = len(day_dates)
    dow = np.array([_dt.date.fromisoformat(str(d)).weekday() for d in day_dates])
    angle = 2 * np.pi * np.arange(n_bins) / n_bins
    feats = np.zeros((n_days, n_bins, 9), dtype=np.float32)
    feats[:, :, 0] = np.sin(angle)[None, :]
    feats[:, :, 1] = np.cos(angle)[None, :]
    for d in range(n_days):
        feats[d, :, 2 + dow[d]] = 1.0
    return feats


def _expected_flow_features(dep, arr, cap, day_dates, split_code, horizon) -> np.ndarray:
    """
    Expected net flow (arrivals - departures) per station over the next
    `horizon` bins, divided by station capacity.

    The expectation is the average over TRAINING days only, computed separately
    for weekdays and weekends, so validation and test demand never leak in.
    The window at bin t covers bins t .. t+horizon-1 (cut off at the end of the
    day), i.e. the demand that is about to be replayed.

    Output: float32 [days, bins, stations]
    """
    n_days, n_bins, n_stations = dep.shape
    weekend = np.array([_dt.date.fromisoformat(str(d)).weekday() >= 5 for d in day_dates])
    train = np.asarray(split_code) == SPLIT_CODES["train"]
    if not train.any():
        raise ValueError("Flow features need at least one training day")

    net = arr.astype(np.float64) - dep.astype(np.float64)
    profiles = np.zeros((2, n_bins, n_stations))
    for kind in (0, 1):  # 0 = weekday, 1 = weekend
        mask = train & (weekend == bool(kind))
        profiles[kind] = net[mask if mask.any() else train].mean(axis=0)

    # Sum over the next `horizon` bins using cumulative sums
    csum = np.concatenate([np.zeros((2, 1, n_stations)), np.cumsum(profiles, axis=1)], axis=1)
    start = np.arange(n_bins)
    end = np.minimum(start + horizon, n_bins)
    window = (csum[:, end, :] - csum[:, start, :]) / cap[None, None, :]
    return window[weekend.astype(int)].astype(np.float32)


# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
class BikeEnv(gym.Env):
    """Bike-share rebalancing environment. See module docstring."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: dict,
        split: str = "train",
        feature_groups=("time", "weather"),
        move_size: int = None,
        move_penalty: float = None,
        reward_scale: float = None,
        initial_fraction: float = None,
        flow_horizon: int = None,
        action_mode: str = None,
        ranked_k: int = None,
    ):
        """
        Inputs:
            data            dict from data_io.load_condition
            split           "train", "val" or "test" (which days the env may use)
            feature_groups  subset of {"time", "weather", "flow"} added to the observation
            move_size, move_penalty, reward_scale, initial_fraction, flow_horizon,
            action_mode, ranked_k
                            default to the values in config
        """
        super().__init__()
        self.dep = data["departures"].astype(np.int64)
        self.arr = data["arrivals"].astype(np.int64)
        self.cap = data["capacity"].astype(np.int64)
        self.S = int(self.cap.shape[0])
        self.B = int(self.dep.shape[1])
        self.n_days_total = int(self.dep.shape[0])

        self.move_size = config.MOVE_SIZE if move_size is None else move_size
        self.move_penalty = config.MOVE_PENALTY if move_penalty is None else move_penalty
        self.reward_scale = config.REWARD_SCALE if reward_scale is None else reward_scale
        self.init_frac = (
            config.INITIAL_INVENTORY_FRACTION if initial_fraction is None else initial_fraction
        )

        if split not in SPLIT_CODES:
            raise ValueError(f"split must be one of {list(SPLIT_CODES)}")
        self.split = split
        self.days = np.flatnonzero(data["split_code"] == SPLIT_CODES[split])
        if len(self.days) == 0:
            raise ValueError(f"No days in split {split!r}")

        self.feature_groups = tuple(feature_groups)
        unknown = set(self.feature_groups) - {"time", "weather", "flow"}
        if unknown:
            raise ValueError(f"Unknown feature groups: {unknown}")

        # Precompute per day/bin feature blocks so step() stays cheap
        blocks = []
        if "time" in self.feature_groups:
            blocks.append(_time_features(data["day_dates"], self.B))
        if "weather" in self.feature_groups:
            blocks.append(_engineer_weather(data["weather"], [str(n) for n in data["weather_names"]]))
        if "flow" in self.feature_groups:
            horizon = config.FLOW_HORIZON_BINS if flow_horizon is None else flow_horizon
            blocks.append(
                _expected_flow_features(
                    data["departures"], data["arrivals"], self.cap,
                    data["day_dates"], data["split_code"], horizon,
                )
            )
        self.extra = np.concatenate(blocks, axis=-1) if blocks else None
        extra_dim = 0 if self.extra is None else self.extra.shape[-1]

        self.obs_dim = self.S + extra_dim
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_mode = config.ACTION_MODE if action_mode is None else action_mode
        if self.action_mode not in ("pairs", "ranked"):
            raise ValueError("action_mode must be 'pairs' or 'ranked'")
        if self.action_mode == "ranked":
            k = config.RANKED_K if ranked_k is None else ranked_k
            self.K = max(1, min(k, self.S // 2))  # sources and destinations never overlap
            self.action_space = spaces.Discrete(1 + self.K * self.K)
        else:
            self.K = 0
            self.action_space = spaces.Discrete(n_actions(self.S))

        self.day = int(self.days[0])
        self.t = 0
        self.inv = np.zeros(self.S, dtype=np.int64)

    # ------------------------------------------------------------------
    def inventory_fraction(self) -> np.ndarray:
        return self.inv / self.cap

    def _obs(self) -> np.ndarray:
        t = min(self.t, self.B - 1)
        parts = [self.inventory_fraction().astype(np.float32)]
        if self.extra is not None:
            parts.append(self.extra[self.day, t])
        return np.clip(np.concatenate(parts), -5.0, 5.0).astype(np.float32)

    def _ranked_pair(self, action: int):
        """(src, dst) for a ranked-mode action, using the current inventory."""
        if action == 0:
            return None
        i, j = divmod(action - 1, self.K)
        order = np.argsort(self.inv / self.cap, kind="stable")  # emptiest first
        src, dst = int(order[-1 - i]), int(order[j])
        return None if src == dst else (src, dst)

    def reset(self, seed=None, options=None):
        """
        options={"day": i} replays day index i of the dataset (must be in this
        env's split). Without it, a random day from the split is used.
        """
        super().reset(seed=seed)
        if options and "day" in options:
            self.day = int(options["day"])
            if self.day not in self.days:
                raise ValueError(f"Day {self.day} is not in split {self.split!r}")
        else:
            self.day = int(self.np_random.choice(self.days))
        self.t = 0
        self.inv = np.round(self.cap * self.init_frac).astype(np.int64)
        self.inv = np.minimum(self.inv, self.cap)
        return self._obs(), {"day": self.day}

    def step(self, action):
        moved = 0
        if self.action_mode == "ranked":
            pair = self._ranked_pair(int(action))
        else:
            pair = action_to_pair(int(action), self.S)
        if pair is not None:
            src, dst = pair
            moved = int(min(self.move_size, self.inv[src], self.cap[dst] - self.inv[dst]))
            if moved > 0:
                self.inv[src] -= moved
                self.inv[dst] += moved

        departures = self.dep[self.day, self.t]
        arrivals = self.arr[self.day, self.t]

        # Departures first: a pickup at an empty station is blocked
        served = np.minimum(departures, self.inv)
        unmet_pickups = int((departures - served).sum())
        self.inv -= served

        # Then arrivals: a return at a full station is blocked
        space = self.cap - self.inv
        docked = np.minimum(arrivals, space)
        unmet_returns = int((arrivals - docked).sum())
        self.inv += docked

        reward = -(unmet_pickups + unmet_returns + self.move_penalty * moved) / self.reward_scale

        self.t += 1
        terminated = self.t >= self.B
        info = {
            "unmet_pickups": unmet_pickups,
            "unmet_returns": unmet_returns,
            "moved": moved,
            "demand": int(departures.sum() + arrivals.sum()),
        }
        return self._obs(), float(reward), terminated, False, info
