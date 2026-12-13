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

TRAVEL-TIME EXTENSION (exploratory, OFF by default; see config.TRAVEL_SPEED_KMH)
With travel time on (travel_speed_kmh set):
    - Distance = straight-line (haversine) distance between station coordinates.
      Delay = travel time at the ASSUMED speed, rounded UP to whole 15-minute
      steps (speed = inf gives 0 steps = the instant-move behaviour above).
    - Order within a step: (1) bikes due this step dock at their destination,
      bikes that were waiting first; bikes that do not fit WAIT and retry every
      later step ("arrivals_blocked" counts each newly arrived bike that had to
      wait); (2) the action: bikes leave the source immediately, amount =
      min(MOVE_SIZE, bikes at source, destination space minus bikes already
      heading there); (3) departures; (4) arrivals.
    - Bikes still travelling or waiting when the day ends are dropped
      ("dropped_in_transit"); inventory resets every day anyway.
    - Observation: inventory fractions, then bikes heading to each station /
      capacity (S values), then any feature groups.
With distance_cost on, each move costs MOVE_PENALTY x bikes x (distance /
median distance between the stations), so a median-length move costs as before.
The ranked actions still rank stations by bikes AT the station only.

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


def station_distances_km(lat, lon) -> np.ndarray:
    """Straight-line (haversine) distance in km between every pair of stations."""
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def travel_steps(dist_km: np.ndarray, speed_kmh: float, bin_minutes: int) -> np.ndarray:
    """Travel time in whole steps, rounded up (rounded to 9 decimals first, so
    exactly 15.0 minutes is 1 step, not 2). speed = inf gives 0 steps."""
    minutes = dist_km / speed_kmh * 60.0
    return np.ceil(np.round(minutes / bin_minutes, 9)).astype(np.int64)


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
        travel_speed_kmh: float = None,
        distance_cost: bool = None,
    ):
        """
        Inputs:
            data            dict from data_io.load_condition
            split           "train", "val" or "test" (which days the env may use)
            feature_groups  subset of {"time", "weather", "flow"} added to the observation
            move_size, move_penalty, reward_scale, initial_fraction, flow_horizon,
            action_mode, ranked_k
                            default to the values in config
            travel_speed_kmh  ASSUMED rebalancing speed (km/h, may be inf);
                            None = config.TRAVEL_SPEED_KMH (None = travel time off)
            distance_cost   scale move cost by distance / median distance;
                            None = config.DISTANCE_COST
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

        # Travel-time extension (off unless a speed is given)
        self.travel_speed = (config.TRAVEL_SPEED_KMH if travel_speed_kmh is None
                             else travel_speed_kmh)
        self.travel = self.travel_speed is not None
        self.distance_cost = config.DISTANCE_COST if distance_cost is None else distance_cost
        if self.distance_cost and not self.travel:
            raise ValueError("distance_cost needs travel time on (set travel_speed_kmh)")
        if self.travel:
            self.dist_km = station_distances_km(data["lat"], data["lon"])
            off_diag = self.dist_km[~np.eye(self.S, dtype=bool)]
            self.median_km = float(np.median(off_diag))
            self.cost_scale = self.dist_km / self.median_km
        if self.travel:
            self.delay = travel_steps(self.dist_km, self.travel_speed, config.BIN_MINUTES)
            # pipe[t, s] = bikes due to arrive at station s at the start of step t
            self.pipe = np.zeros((self.B + int(self.delay.max()) + 1, self.S), dtype=np.int64)
            self.waiting = np.zeros(self.S, dtype=np.int64)  # arrived, destination full

        self.obs_dim = self.S + (self.S if self.travel else 0) + extra_dim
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

    def incoming(self) -> np.ndarray:
        """Bikes travelling to, or waiting at, each station (travel time on)."""
        return self.waiting + self.pipe[self.t:].sum(axis=0)

    def _obs(self) -> np.ndarray:
        t = min(self.t, self.B - 1)
        parts = [self.inventory_fraction().astype(np.float32)]
        if self.travel:
            parts.append((self.incoming() / self.cap).astype(np.float32))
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
        if self.travel:  # bikes in transit at the end of the previous day are dropped
            self.pipe[:] = 0
            self.waiting[:] = 0
        return self._obs(), {"day": self.day}

    def step(self, action):
        if self.travel:
            return self._step_travel(action)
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

    def _step_travel(self, action):
        """step() with travel time (see the module docstring for the order of events)."""
        t = self.t

        # 1. Rebalancing bikes due now dock: bikes already waiting first, then new
        #    arrivals. Whatever does not fit waits and retries next step.
        space = self.cap - self.inv
        dock_wait = np.minimum(self.waiting, space)
        self.inv += dock_wait
        self.waiting -= dock_wait
        new = self.pipe[t].copy()
        self.pipe[t] = 0
        dock_new = np.minimum(new, self.cap - self.inv)
        self.inv += dock_new
        blocked = new - dock_new
        self.waiting += blocked

        # 2. The action: bikes leave the source now and arrive after the delay
        moved, move_cost = 0, 0.0
        if self.action_mode == "ranked":
            pair = self._ranked_pair(int(action))
        else:
            pair = action_to_pair(int(action), self.S)
        if pair is not None:
            src, dst = pair
            room = self.cap[dst] - self.inv[dst] - self.incoming()[dst]
            moved = int(min(self.move_size, self.inv[src], max(0, room)))
            if moved > 0:
                self.inv[src] -= moved
                d = int(self.delay[src, dst])
                if d == 0:
                    self.inv[dst] += moved  # instant (speed = inf): room guarantees it fits
                else:
                    self.pipe[t + d, dst] += moved
                scale = self.cost_scale[src, dst] if self.distance_cost else 1.0
                move_cost = self.move_penalty * moved * float(scale)

        # 3-4. Demand, exactly as in step()
        departures = self.dep[self.day, t]
        arrivals = self.arr[self.day, t]
        served = np.minimum(departures, self.inv)
        unmet_pickups = int((departures - served).sum())
        self.inv -= served
        docked = np.minimum(arrivals, self.cap - self.inv)
        unmet_returns = int((arrivals - docked).sum())
        self.inv += docked

        reward = -(unmet_pickups + unmet_returns + move_cost) / self.reward_scale

        self.t += 1
        terminated = self.t >= self.B
        info = {
            "unmet_pickups": unmet_pickups,
            "unmet_returns": unmet_returns,
            "moved": moved,
            "demand": int(departures.sum() + arrivals.sum()),
            "arrivals_blocked": int(blocked.sum()),
            "in_transit": int(self.incoming().sum()),
            "dropped_in_transit": int(self.incoming().sum()) if terminated else 0,
            "move_cost": move_cost,
        }
        return self._obs(), float(reward), terminated, False, info
