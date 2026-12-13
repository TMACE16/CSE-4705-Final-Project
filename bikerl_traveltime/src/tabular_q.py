"""
tabular_q.py

Tabular Q-learning for a SMALL number of stations.

State  = (hour of day, inventory level of each station), where each station's
         inventory fraction is bucketed into len(thresholds)+1 levels
         (default 3: low / medium / high).
Action = the environment's discrete actions (no-op or move between a pair).

The table has hours * levels^stations rows, so it only works for a handful of
stations (5 stations -> 24 * 243 = 5,832 states). That limit is the reason the
project also uses a neural network (DQN) for larger station counts.

Only inventory and hour of day are used here; weather and day of week are not.
"""

import time

import numpy as np

from src import config
from src.evaluate import evaluate_policy

MAX_TABLE_ENTRIES = 50_000_000


class TabularStateEncoder:
    """Turns (inventory fractions, current bin) into one integer state index."""

    def __init__(self, n_stations, bins_per_day, thresholds, n_time_blocks):
        self.n = n_stations
        self.bins_per_day = bins_per_day
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.levels = len(self.thresholds) + 1
        self.n_time_blocks = n_time_blocks
        self.powers = self.levels ** np.arange(n_stations)
        self.n_states = n_time_blocks * int(self.levels ** n_stations)

    def encode(self, inv_fraction, bin_index) -> int:
        levels = np.digitize(inv_fraction, self.thresholds)  # 0 .. levels-1
        inventory_index = int((levels * self.powers).sum())
        block = min(bin_index, self.bins_per_day - 1) * self.n_time_blocks // self.bins_per_day
        return int(block * (self.levels ** self.n) + inventory_index)


def _greedy_action(q_row) -> int:
    """Best action for a state; unvisited states (all zeros) default to no-op."""
    return int(np.argmax(q_row))


def make_greedy_fn(Q, encoder, env):
    """Policy function (obs -> action) that follows the learned table."""

    def act(obs):
        s = encoder.encode(obs[: encoder.n], env.t)
        return _greedy_action(Q[s])

    return act


def train_tabular(env_train, env_val, seed, episodes=None, log=print):
    """
    Train a Q-table with epsilon-greedy exploration.

    Inputs:
        env_train, env_val  BikeEnv objects (inventory-only observations are enough)
        seed                random seed
        episodes            number of training days to replay (config default)
    Output:
        Q       the best Q-table, chosen by validation unmet-demand rate
        encoder the TabularStateEncoder used
        curve   list of dicts (episode, epsilon, train_return, val_unmet_rate)
        seconds wall-clock training time
    """
    episodes = config.TABULAR_EPISODES if episodes is None else episodes
    rng = np.random.default_rng(seed)
    S = env_train.S
    A = env_train.action_space.n

    encoder = TabularStateEncoder(
        S, env_train.B, config.TABULAR_LEVEL_THRESHOLDS, config.TABULAR_TIME_BLOCKS
    )
    if encoder.n_states * A > MAX_TABLE_ENTRIES:
        raise ValueError(
            f"Q-table would have {encoder.n_states * A:,} entries for {S} stations. "
            f"Use fewer stations for tabular Q-learning."
        )

    # Zeros are optimistic because every reward is <= 0, which encourages exploration
    Q = np.zeros((encoder.n_states, A), dtype=np.float32)
    best_Q = Q.copy()
    best_val = np.inf
    curve = []
    decay_episodes = max(1, int(episodes * config.TABULAR_EPS_DECAY_FRACTION))
    start = time.time()

    for ep in range(episodes):
        eps = max(
            config.TABULAR_EPS_END,
            config.TABULAR_EPS_START
            - (config.TABULAR_EPS_START - config.TABULAR_EPS_END) * ep / decay_episodes,
        )
        day = int(rng.choice(env_train.days))
        obs, _ = env_train.reset(options={"day": day})
        s = encoder.encode(obs[:S], env_train.t)
        ep_return = 0.0
        done = False

        while not done:
            if rng.random() < eps:
                a = int(rng.integers(A))
            else:
                q = Q[s]
                a = int(rng.choice(np.flatnonzero(q == q.max())))  # random tie-break

            obs, reward, terminated, truncated, _ = env_train.step(a)
            done = terminated or truncated
            s_next = encoder.encode(obs[:S], env_train.t)
            target = reward if done else reward + config.TABULAR_GAMMA * Q[s_next].max()
            Q[s, a] += config.TABULAR_ALPHA * (target - Q[s, a])
            s = s_next
            ep_return += reward

        if (ep + 1) % config.TABULAR_EVAL_EVERY == 0 or ep == episodes - 1:
            val = evaluate_policy(env_val, make_greedy_fn(Q, encoder, env_val))
            curve.append(
                {"episode": ep + 1, "epsilon": eps, "train_return": ep_return,
                 "val_unmet_rate": val["unmet_rate"]}
            )
            if val["unmet_rate"] < best_val:
                best_val = val["unmet_rate"]
                best_Q = Q.copy()
            log(f"    ep {ep + 1:5d}  eps {eps:.2f}  val unmet {val['unmet_rate']:.4f}")

    return best_Q, encoder, curve, time.time() - start
