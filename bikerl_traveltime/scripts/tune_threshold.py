"""
tune_threshold.py

Grid-search the threshold rule's cutoffs ("too empty" = low, "too full" = high)
on VALIDATION days, with the move size fixed (config.MOVE_SIZE). Every setting's
unmet rate and bikes moved is recorded, so the rule's whole trade-off curve
(unmet demand vs bikes moved) can be compared with the agents.

    python -m scripts.tune_threshold                  # tune on validation days
    python -m scripts.tune_threshold --evaluate-test  # final step: test days

Outputs
    results/threshold_grid.csv        every setting on validation days, with
                                      on_front = on the validation trade-off
                                      curve (no other setting has both fewer
                                      moves and lower unmet), best = lowest
                                      validation unmet rate (ties: fewer moves)
    results/threshold_tuned_test.csv  (--evaluate-test) every on_front setting
                                      on test days
    results/baselines.csv             the best setting as algorithm
                                      "threshold_tuned" (val; test with --evaluate-test)
    results/per_day.csv               per-day rows for every evaluated setting

Settings are chosen from validation numbers only; --evaluate-test reads the
choices from threshold_grid.csv and never changes them.
"""

import argparse

import pandas as pd

from src import config
from src.baselines import ThresholdPolicy
from src.data_io import load_condition
from src.env import BikeEnv
from src.evaluate import evaluate_policy
from src.utils import (PER_DAY_KEYS, append_results, assumption_columns, check_new_file,
                       metrics_to_row, per_day_rows)

GRID_KEYS = ["n_stations", "low", "high", "split"]
BASELINE_KEYS = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed", "split"]


def setting_name(low, high) -> str:
    return f"low{low:g}_high{high:g}"


def run_keys(n, low, high, algorithm):
    return {"algorithm": algorithm, "n_stations": n, "features": setting_name(low, high),
            "move_penalty": config.MOVE_PENALTY, "select_by": "val_grid", "seed": 0}


def mark_front(grid: pd.DataFrame) -> pd.Series:
    """True for settings no other setting beats on both bikes moved and unmet rate."""
    order = grid.sort_values(["bikes_moved", "unmet_rate"])
    on_front, best_unmet = pd.Series(False, index=grid.index), float("inf")
    for idx, row in order.iterrows():
        if row["unmet_rate"] < best_unmet:
            on_front[idx] = True
            best_unmet = row["unmet_rate"]
    return on_front


def tune(counts, overwrite):
    check_new_file(config.THRESHOLD_GRID_PATH, overwrite)
    grid_rows, base_rows, day_rows = [], [], []
    for n in counts:
        data = load_condition(config.condition_path(n))
        env = BikeEnv(data, split="val", feature_groups=())
        rows = []
        for low in config.THRESHOLD_GRID_LOW:
            for high in config.THRESHOLD_GRID_HIGH:
                m = evaluate_policy(env, ThresholdPolicy(env.S, low, high,
                                                         use_incoming=env.travel).act)
                rows.append({"n_stations": n, "low": low, "high": high, "split": "val",
                             "hand_set": low == config.THRESHOLD_LOW
                                         and high == config.THRESHOLD_HIGH,
                             **metrics_to_row(m)})
        grid = pd.DataFrame(rows)
        grid["on_front"] = mark_front(grid)
        best_idx = grid.sort_values(["unmet_rate", "bikes_moved"]).index[0]
        grid["best"] = grid.index == best_idx
        best, hand = grid.loc[best_idx], grid[grid["hand_set"]].iloc[0]

        # Sanity check: the hand-set rule is in the grid, so tuning cannot lose to it
        assert best["unmet_rate"] <= hand["unmet_rate"], "tuned rule worse than hand-set rule"
        print(f"\n{n} stations, validation days ({len(grid)} settings, "
              f"{int(grid['on_front'].sum())} on the trade-off curve)")
        print(f"  hand-set {setting_name(hand['low'], hand['high']):16s} "
              f"unmet {hand['unmet_rate']:.4f}  moved {int(hand['bikes_moved'])}")
        print(f"  best     {setting_name(best['low'], best['high']):16s} "
              f"unmet {best['unmet_rate']:.4f}  moved {int(best['bikes_moved'])}")
        front = grid[grid["on_front"]].sort_values("bikes_moved")
        for _, r in front.iterrows():
            print(f"    curve  {setting_name(r['low'], r['high']):16s} "
                  f"unmet {r['unmet_rate']:.4f}  moved {int(r['bikes_moved'])}")
        grid_rows.append(grid)

        m = evaluate_policy(env, ThresholdPolicy(env.S, best["low"], best["high"],
                                                 use_incoming=env.travel).act)
        keys = run_keys(n, best["low"], best["high"], "threshold_tuned")
        base_rows.append({**keys, "split": "val", **metrics_to_row(m)})
        day_rows += per_day_rows(keys, "val", m, data["day_dates"])

    grid = pd.concat(grid_rows, ignore_index=True).assign(**assumption_columns())
    grid.to_csv(config.THRESHOLD_GRID_PATH, index=False)
    append_results(pd.DataFrame(base_rows), config.BASELINE_RESULTS_PATH, BASELINE_KEYS, overwrite)
    append_results(pd.DataFrame(day_rows), config.PER_DAY_PATH, PER_DAY_KEYS, overwrite)
    print(f"\nSaved {config.THRESHOLD_GRID_PATH}")


def evaluate_test(counts, overwrite):
    """Evaluate the validation-chosen settings (best + trade-off curve) on test days."""
    if not config.THRESHOLD_GRID_PATH.exists():
        raise FileNotFoundError("Run `python -m scripts.tune_threshold` first.")
    check_new_file(config.THRESHOLD_TEST_PATH, overwrite)
    grid = pd.read_csv(config.THRESHOLD_GRID_PATH)
    test_rows, base_rows, day_rows = [], [], []
    for n in counts:
        chosen = grid[(grid["n_stations"] == n) & (grid["on_front"] | grid["best"])]
        if chosen.empty:
            raise ValueError(f"No tuned settings for {n} stations in {config.THRESHOLD_GRID_PATH}")
        data = load_condition(config.condition_path(n))
        env = BikeEnv(data, split="test", feature_groups=())
        for _, r in chosen.iterrows():
            m = evaluate_policy(env, ThresholdPolicy(env.S, r["low"], r["high"],
                                                     use_incoming=env.travel).act)
            test_rows.append({"n_stations": n, "low": r["low"], "high": r["high"], "split": "test",
                              "best": bool(r["best"]), "val_unmet_rate": r["unmet_rate"],
                              "val_bikes_moved": r["bikes_moved"], **metrics_to_row(m)})
            keys = run_keys(n, r["low"], r["high"], "threshold_curve")
            day_rows += per_day_rows(keys, "test", m, data["day_dates"])
            if r["best"]:
                keys = run_keys(n, r["low"], r["high"], "threshold_tuned")
                base_rows.append({**keys, "split": "test", **metrics_to_row(m)})
                day_rows += per_day_rows(keys, "test", m, data["day_dates"])
        print(f"  {n} stations: {len(chosen)} validation-chosen settings evaluated on test days")
    pd.DataFrame(test_rows).assign(**assumption_columns()).to_csv(config.THRESHOLD_TEST_PATH,
                                                                   index=False)
    append_results(pd.DataFrame(base_rows), config.BASELINE_RESULTS_PATH, BASELINE_KEYS, overwrite)
    append_results(pd.DataFrame(day_rows), config.PER_DAY_PATH, PER_DAY_KEYS, overwrite)
    print(f"Saved {config.THRESHOLD_TEST_PATH}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Tune the threshold rule on validation days.")
    p.add_argument("--counts", type=int, nargs="+", default=config.STATION_COUNTS)
    p.add_argument("--evaluate-test", action="store_true",
                   help="final step: evaluate the already-chosen settings on test days")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing existing tuning / test files")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.evaluate_test:
        evaluate_test(args.counts, args.overwrite)
    else:
        tune(args.counts, args.overwrite)


if __name__ == "__main__":
    main()
