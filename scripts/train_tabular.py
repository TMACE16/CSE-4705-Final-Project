"""
train_tabular.py

Train tabular Q-learning (inventory buckets + hour of day) on a small station
set, one run per move penalty and seed, and evaluate the best checkpoint
(lowest validation unmet rate) on val and test.

    python -m scripts.train_tabular
    python -m scripts.train_tabular --episodes 500 --seeds 0 1
    python -m scripts.train_tabular --move-penalties 0.05 0.2 1.0   # penalty sweep

Existing results and model files are never replaced unless --overwrite is given.
"""

import argparse

import numpy as np
import pandas as pd

from src import config
from src.data_io import load_condition
from src.env import BikeEnv
from src.evaluate import evaluate_policy
from src.tabular_q import make_greedy_fn, train_tabular
from src.utils import (PER_DAY_KEYS, append_results, check_new_file, metrics_to_row,
                       penalty_tag, per_day_rows)

KEY_COLS = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed", "split"]
CURVE_KEYS = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed",
              "episode"]
SELECT_BY = "val_unmet"  # train_tabular keeps the Q-table with the lowest validation unmet rate


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train tabular Q-learning.")
    p.add_argument("--stations", type=int, default=config.TABULAR_STATIONS)
    p.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    p.add_argument("--episodes", type=int, default=config.TABULAR_EPISODES)
    p.add_argument("--action-mode", choices=["pairs", "ranked"], default=config.ACTION_MODE)
    p.add_argument("--move-penalties", type=float, nargs="+", default=[config.MOVE_PENALTY],
                   help="penalty per bike moved; one full set of runs per value")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing existing results / model files")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data = load_condition(config.condition_path(args.stations))
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    algo = "tabular_q" if args.action_mode == "pairs" else "tabular_q_ranked"
    path = lambda pen, seed: (config.MODELS_DIR
                              / f"{algo}_{args.stations}st_{penalty_tag(pen)}_seed{seed}.npy")
    runs = [(p, s) for p in args.move_penalties for s in args.seeds]
    for penalty, seed in runs:  # fail before any training, not halfway through
        check_new_file(path(penalty, seed), args.overwrite)

    rows, curve_rows, day_rows = [], [], []
    for penalty, seed in runs:
        print(f"\nTabular Q-learning: {args.stations} stations, "
              f"move penalty {penalty:g}, seed {seed}")
        make = lambda split: BikeEnv(data, split, feature_groups=(),
                                     action_mode=args.action_mode, move_penalty=penalty)
        env_train, env_val, env_test = make("train"), make("val"), make("test")

        Q, encoder, curve, seconds = train_tabular(env_train, env_val, seed, args.episodes)
        np.save(path(penalty, seed), Q)

        keys = {"algorithm": algo, "n_stations": args.stations, "features": "inventory_hour",
                "move_penalty": penalty, "select_by": SELECT_BY, "seed": seed}
        for split, env in (("val", env_val), ("test", env_test)):
            m = evaluate_policy(env, make_greedy_fn(Q, encoder, env))
            rows.append({**keys, "split": split, "train_seconds": seconds,
                         **metrics_to_row(m)})
            day_rows += per_day_rows(keys, split, m, data["day_dates"])
            if split == "val":  # test numbers are saved, not printed, until the final report
                print(f"  val: unmet rate {m['unmet_rate']:.4f}  moved {m['bikes_moved']}  "
                      f"noop share {m['noop_share']:.2f}")
        for c in curve:
            curve_rows.append({**keys, **c})

    append_results(pd.DataFrame(rows), config.RUN_RESULTS_PATH, KEY_COLS, args.overwrite)
    append_results(pd.DataFrame(curve_rows), config.CURVES_PATH, CURVE_KEYS, args.overwrite)
    append_results(pd.DataFrame(day_rows), config.PER_DAY_PATH, PER_DAY_KEYS, args.overwrite)
    print(f"\nResults saved to {config.RUN_RESULTS_PATH}")


if __name__ == "__main__":
    main()
