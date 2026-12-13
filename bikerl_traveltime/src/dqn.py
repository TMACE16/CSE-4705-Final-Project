"""
dqn.py

Deep Q-Network for the bike rebalancing environment.

    - QNetwork: a small MLP mapping the observation to one Q-value per action
    - ReplayBuffer: fixed-size circular buffer of transitions
    - train_dqn: epsilon-greedy training with a target network, optional Double
      DQN, and checkpoint selection on validation days (by reward, which
      includes the move penalty, or by unmet-demand rate; see DQN_SELECT_BY)

Requires PyTorch (install the build for your machine from pytorch.org).
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config
from src.evaluate import evaluate_policy
from src.utils import set_seed


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork(nn.Module):
    """MLP: observation -> Q-value for every action."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Circular buffer storing (obs, action, reward, next_obs, done)."""

    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        i = self.pos
        self.obs[i] = obs
        self.act[i] = action
        self.rew[i] = reward
        self.next_obs[i] = next_obs
        self.done[i] = done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size: int, rng, device):
        idx = rng.integers(0, self.size, size=batch_size)
        t = lambda a: torch.as_tensor(a[idx], device=device)
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.done)


def make_greedy_fn(net: QNetwork, device):
    """Policy function (obs -> action) that follows the network's best Q-value."""

    def act(obs):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            return int(net(x).argmax(dim=1).item())

    return act


def _gradient_step(online, target, optimizer, buffer, rng, device, gamma, batch, double):
    o, a, r, n, d = buffer.sample(batch, rng, device)
    q = online(o).gather(1, a.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        if double:
            best_next = online(n).argmax(dim=1, keepdim=True)
            q_next = target(n).gather(1, best_next).squeeze(1)
        else:
            q_next = target(n).max(dim=1).values
        y = r + gamma * (1.0 - d) * q_next
    loss = F.smooth_l1_loss(q, y)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
    optimizer.step()
    return float(loss.item())


def train_dqn(env_train, env_val, seed: int, episodes: int = None, double: bool = None,
              device=None, log=print, select_by: str = None):
    """
    Train a DQN. Each episode replays one random training day (96 steps).

    Inputs:
        env_train, env_val  BikeEnv objects with the SAME feature groups and move penalty
        seed                random seed
        episodes            training days to replay (config default)
        double              use Double DQN targets (config default)
        device              torch device (CUDA if available)
        select_by           "val_reward" or "val_unmet" (config.DQN_SELECT_BY default)
    Output:
        net      QNetwork loaded with the best weights on validation days
        curve    list of dicts (episode, epsilon, train_return, val_unmet_rate,
                 val_reward_per_day, val_bikes_moved, loss)
        seconds  wall-clock training time
    """
    episodes = config.DQN_EPISODES if episodes is None else episodes
    double = config.DQN_DOUBLE if double is None else double
    device = get_device() if device is None else device
    select_by = config.DQN_SELECT_BY if select_by is None else select_by
    if select_by not in ("val_reward", "val_unmet"):
        raise ValueError("select_by must be 'val_reward' or 'val_unmet'")

    set_seed(seed)
    rng = np.random.default_rng(seed)

    obs_dim = env_train.observation_space.shape[0]
    n_actions = env_train.action_space.n

    online = QNetwork(obs_dim, n_actions, config.DQN_HIDDEN).to(device)
    target = copy.deepcopy(online)
    optimizer = torch.optim.Adam(online.parameters(), lr=config.DQN_LR)
    buffer = ReplayBuffer(config.DQN_BUFFER, obs_dim)

    decay_episodes = max(1, int(episodes * config.DQN_EPS_DECAY_FRACTION))
    best_val = np.inf
    best_state = None
    curve = []
    total_steps = 0
    last_loss = float("nan")
    start = time.time()

    for ep in range(episodes):
        eps = max(
            config.DQN_EPS_END,
            config.DQN_EPS_START
            - (config.DQN_EPS_START - config.DQN_EPS_END) * ep / decay_episodes,
        )
        day = int(rng.choice(env_train.days))
        obs, _ = env_train.reset(options={"day": day})
        ep_return = 0.0
        done = False

        while not done:
            if rng.random() < eps:
                if rng.random() < config.DQN_NOOP_EXPLORE_PROB:
                    action = 0  # do nothing: random moves are mostly harmful
                else:
                    action = int(rng.integers(n_actions))
            else:
                with torch.no_grad():
                    x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(online(x).argmax(dim=1).item())

            next_obs, reward, terminated, truncated, _ = env_train.step(action)
            done = terminated or truncated
            buffer.add(obs, action, reward, next_obs, float(terminated))
            obs = next_obs
            ep_return += reward
            total_steps += 1

            if (
                total_steps >= config.DQN_LEARNING_STARTS
                and total_steps % config.DQN_UPDATE_EVERY == 0
                and len(buffer) >= config.DQN_BATCH
            ):
                last_loss = _gradient_step(
                    online, target, optimizer, buffer, rng, device,
                    config.DQN_GAMMA, config.DQN_BATCH, double,
                )
            if total_steps % config.DQN_TARGET_UPDATE_STEPS == 0:
                target.load_state_dict(online.state_dict())

        if (ep + 1) % config.DQN_EVAL_EVERY == 0 or ep == episodes - 1:
            val = evaluate_policy(env_val, make_greedy_fn(online, device))
            curve.append(
                {"episode": ep + 1, "epsilon": eps, "train_return": ep_return,
                 "val_unmet_rate": val["unmet_rate"],
                 "val_reward_per_day": val["mean_reward_per_day"],
                 "val_bikes_moved": val["bikes_moved"], "loss": last_loss}
            )
            # Lower is better: unmet rate, or minus the reward (reward is <= 0)
            score = val["unmet_rate"] if select_by == "val_unmet" else -val["mean_reward_per_day"]
            if score < best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
            log(f"    ep {ep + 1:5d}  eps {eps:.2f}  val unmet {val['unmet_rate']:.4f}  "
                f"val reward/day {val['mean_reward_per_day']:.2f}  moved {val['bikes_moved']}")

    online.load_state_dict(best_state)
    return online, curve, time.time() - start
