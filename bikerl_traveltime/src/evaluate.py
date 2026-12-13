"""
evaluate.py

One evaluation function used for every policy (baselines and learned agents),
so all comparisons run in the same simulator on the same days.
"""

import numpy as np


def evaluate_policy(env, act_fn, days=None) -> dict:
    """
    Replay days through the environment with a fixed policy.

    Inputs:
        env     a BikeEnv
        act_fn  function obs -> action index (e.g. policy.act)
        days    day indices to replay; defaults to every day in env's split

    Output: dict with
        unmet_rate          (unmet pickups + unmet returns) / (all attempted
                            departures + arrivals), the primary metric
        unmet_pickups, unmet_returns, demand, bikes_moved
        noop_share          fraction of steps where the policy chose to do nothing
        total_reward        summed over all days (scaled units)
        mean_reward_per_day
        n_days
        days                day indices replayed, in order
        per_day_unmet_rate, per_day_unmet, per_day_demand, per_day_bikes_moved
                            lists, one value per day (for paired comparisons)
    """
    days = env.days if days is None else days
    tot_pick = tot_ret = tot_dem = tot_moved = 0
    n_steps = n_noop = 0
    total_reward = 0.0
    per_day, per_day_unmet, per_day_dem, per_day_moved = [], [], [], []
    travel = {"arrivals_blocked": 0, "dropped_in_transit": 0, "move_cost": 0.0}
    has_travel = False  # only travel-time runs report these counters

    for day in days:
        obs, _ = env.reset(options={"day": int(day)})
        done = False
        d_pick = d_ret = d_dem = d_moved = 0
        while not done:
            action = act_fn(obs)
            n_steps += 1
            n_noop += int(action == 0)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            d_pick += info["unmet_pickups"]
            d_ret += info["unmet_returns"]
            d_dem += info["demand"]
            d_moved += info["moved"]
            total_reward += reward
            if "arrivals_blocked" in info:
                has_travel = True
                for k in travel:
                    travel[k] += info[k]
        tot_pick += d_pick
        tot_ret += d_ret
        tot_dem += d_dem
        tot_moved += d_moved
        per_day.append((d_pick + d_ret) / d_dem if d_dem else 0.0)
        per_day_unmet.append(int(d_pick + d_ret))
        per_day_dem.append(int(d_dem))
        per_day_moved.append(int(d_moved))

    n_days = len(days)
    out = {} if not has_travel else {
        # travel time only: bikes that found a full destination and had to wait,
        # bikes still travelling/waiting at day end (dropped), total move cost
        "arrivals_blocked": int(travel["arrivals_blocked"]),
        "dropped_in_transit": int(travel["dropped_in_transit"]),
        "move_cost": float(travel["move_cost"]),
    }
    return {
        **out,
        "unmet_rate": (tot_pick + tot_ret) / tot_dem if tot_dem else 0.0,
        "unmet_pickups": int(tot_pick),
        "unmet_returns": int(tot_ret),
        "demand": int(tot_dem),
        "bikes_moved": int(tot_moved),
        "noop_share": float(n_noop / n_steps) if n_steps else 0.0,
        "total_reward": float(total_reward),
        "mean_reward_per_day": float(total_reward / n_days) if n_days else 0.0,
        "n_days": int(n_days),
        "days": [int(d) for d in days],
        "per_day_unmet_rate": [float(x) for x in per_day],
        "per_day_unmet": per_day_unmet,
        "per_day_demand": per_day_dem,
        "per_day_bikes_moved": per_day_moved,
    }
