"""
train_dqn.py

Train a DQN for one or more feature conditions, move penalties and seeds, then
evaluate the best checkpoint (chosen on validation days) on val and test.

    python -m scripts.train_dqn --stations 30
    python -m scripts.train_dqn --stations 50 --features full no_weather --seeds 0 1 2
    python -m scripts.train_dqn --stations 5 --episodes 50      # quick check
    python -m scripts.train_dqn --stations 30 --action-mode ranked \
        --move-penalties 0.05 0.1 0.2 0.4 0.7 1.0 --seeds 0 1 2  # penalty sweep

Existing results and model files are never replaced unless --overwrite is given.
"""

import argparse

import pandas as pd
import torch

from src import config
from src.data_io import load_condition
from src.dqn import get_device, make_greedy_fn, train_dqn
from src.env import BikeEnv
from src.evaluate import evaluate_policy
from src.utils import (PER_DAY_KEYS, append_results, check_new_file, metrics_to_row,
                       penalty_tag, per_day_rows)

KEY_COLS = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed", "split"]
CURVE_KEYS = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed",
              "episode"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train DQN agents.")
    p.add_argument("--stations", type=int, required=True)
    p.add_argument("--features", nargs="+", default=["full"],
                   choices=list(config.FEATURE_CONDITIONS))
    p.add_argument("--seeds", type=int, nargs="+", default=config.SEEDS)
    p.add_argument("--episodes", type=int, default=config.DQN_EPISODES)
    p.add_argument("--action-mode", choices=["pairs", "ranked"], default=config.ACTION_MODE)
    p.add_argument("--move-penalties", type=float, nargs="+", default=[config.MOVE_PENALTY],
                   help="penalty per bike moved; one full set of runs per value")
    p.add_argument("--select-by", choices=["val_reward", "val_unmet"],
                   default=config.DQN_SELECT_BY, help="checkpoint rule (validation days)")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing existing results / model files")
    return p.parse_args(argv)


def model_path(algo, n_stations, feature_name, penalty, select_by, seed):
    # Runs chosen by the old rule keep the old name; the new rule is marked "_rew"
    sel = "" if select_by == "val_unmet" else "_rew"
    return (config.MODELS_DIR
            / f"{algo}_{n_stations}st_{feature_name}_{penalty_tag(penalty)}{sel}_seed{seed}.pt")


def main(argv=None):
    args = parse_args(argv)
    device = get_device()
    print(f"Using device: {device}")
    data = load_condition(config.condition_path(args.stations))
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    algo = "dqn" if args.action_mode == "pairs" else "dqn_ranked"
    runs = [(p, f, s) for p in args.move_penalties for f in args.features for s in args.seeds]
    for penalty, feature_name, seed in runs:  # fail before any training, not halfway through
        check_new_file(model_path(algo, args.stations, feature_name, penalty, args.select_by,
                                  seed), args.overwrite)

    rows, curve_rows, day_rows = [], [], []
    for penalty, feature_name, seed in runs:
        groups = config.FEATURE_CONDITIONS[feature_name]
        print(f"\nDQN: {args.stations} stations, features={feature_name}, "
              f"move penalty {penalty:g}, select by {args.select_by}, seed {seed}")
        make = lambda split: BikeEnv(data, split, feature_groups=groups,
                                     action_mode=args.action_mode, move_penalty=penalty)
        env_train, env_val, env_test = make("train"), make("val"), make("test")

        net, curve, seconds = train_dqn(env_train, env_val, seed, args.episodes,
                                        device=device, select_by=args.select_by)
        torch.save(net.state_dict(), model_path(algo, args.stations, feature_name, penalty,
                                                args.select_by, seed))

        keys = {"algorithm": algo, "n_stations": args.stations, "features": feature_name,
                "move_penalty": penalty, "select_by": args.select_by, "seed": seed}
        for split, env in (("val", env_val), ("test", env_test)):
            m = evaluate_policy(env, make_greedy_fn(net, device))
            rows.append({**keys, "split": split, "train_seconds": seconds,
                         **metrics_to_row(m)})
            day_rows += per_day_rows(keys, split, m, data["day_dates"])
            if split == "val":  # test numbers are saved, not printed, until the final report
                print(f"  val: unmet rate {m['unmet_rate']:.4f}  moved {m['bikes_moved']}  "
                      f"noop share {m['noop_share']:.2f}  ({seconds / 60:.1f} min)")
        for c in curve:
            curve_rows.append({**keys, **c})

    append_results(pd.DataFrame(rows), config.RUN_RESULTS_PATH, KEY_COLS, args.overwrite)
    append_results(pd.DataFrame(curve_rows), config.CURVES_PATH, CURVE_KEYS, args.overwrite)
    append_results(pd.DataFrame(day_rows), config.PER_DAY_PATH, PER_DAY_KEYS, args.overwrite)
    print(f"\nResults saved to {config.RUN_RESULTS_PATH}")


if __name__ == "__main__":
    main()
