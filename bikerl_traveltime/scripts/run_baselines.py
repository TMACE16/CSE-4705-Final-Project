"""
run_baselines.py

Evaluate the no-move, hand-set threshold rule, move-every-step control and
random baselines on the validation and test days for each station-count
condition and move penalty. Per-day results go to results/per_day.csv.

The baselines do not learn, so the penalty changes only their reward, not their
unmet rate; running them per penalty gives every agent row a matching
comparison row. Baselines are deterministic: re-running one that is already in
baselines.csv keeps the existing row (and stops if the numbers ever differ).

    python -m scripts.run_baselines
    python -m scripts.run_baselines --counts 5 30
    python -m scripts.run_baselines --counts 30 --move-penalties 0.05 0.2 1.0
"""

import argparse

import pandas as pd

from src import config
from src.baselines import MoveEveryStepPolicy, NoMovePolicy, RandomPolicy, ThresholdPolicy
from src.data_io import load_condition
from src.env import BikeEnv
from src.evaluate import evaluate_policy
from src.utils import PER_DAY_KEYS, append_results, metrics_to_row, per_day_rows

KEY_COLS = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed", "split"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate baseline policies.")
    p.add_argument("--counts", type=int, nargs="+", default=config.STATION_COUNTS)
    p.add_argument("--move-penalties", type=float, nargs="+", default=[config.MOVE_PENALTY],
                   help="penalty per bike moved; one evaluation per value")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing existing rows whose numbers differ")
    p.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"],
                   help="'val' while choosing settings; add 'test' only for the final report")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rows, day_rows = [], []
    for n in args.counts:
        data = load_condition(config.condition_path(n))
        for penalty in args.move_penalties:
            for split in args.splits:
                # Baselines only read inventory, so observations carry no extra features
                env = BikeEnv(data, split=split, feature_groups=(), move_penalty=penalty)
                # With travel time on, the rules also count bikes already on their way
                policies = [NoMovePolicy(), ThresholdPolicy(env.S, use_incoming=env.travel),
                            MoveEveryStepPolicy(env.S, use_incoming=env.travel),
                            RandomPolicy(env.S, seed=0)]
                for policy in policies:
                    m = evaluate_policy(env, policy.act)
                    keys = {"algorithm": policy.name, "n_stations": n,
                            "features": "inventory_only", "move_penalty": penalty,
                            "select_by": "none", "seed": 0}
                    rows.append({**keys, "split": split, **metrics_to_row(m)})
                    day_rows += per_day_rows(keys, split, m, data["day_dates"])
                    print(f"  {n:3d} stations  pen {penalty:<5g} {split:4s}  "
                          f"{policy.name:16s}  unmet rate {m['unmet_rate']:.4f}  "
                          f"moved {m['bikes_moved']:5d}  reward/day {m['mean_reward_per_day']:.2f}")
    table = append_results(pd.DataFrame(rows), config.BASELINE_RESULTS_PATH, KEY_COLS,
                           args.overwrite)
    append_results(pd.DataFrame(day_rows), config.PER_DAY_PATH, PER_DAY_KEYS, args.overwrite)
    print(f"\nSaved {len(table)} rows to {config.BASELINE_RESULTS_PATH}")
    return table


if __name__ == "__main__":
    main()
