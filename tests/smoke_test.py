"""
smoke_test.py

Runs the WHOLE project on synthetic data in a temporary folder, in a few
minutes on a laptop:

    synthetic data -> data pipeline -> baselines -> tabular Q-learning ->
    DQN -> summary table and figures

and checks the simulator's invariants. It does not touch your real data folders.

Run from the project root:
    python tests/smoke_test.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "tests"))

# Point the project at a temporary folder BEFORE importing config
ROOT = Path(tempfile.mkdtemp(prefix="bikerl_smoke_"))
os.environ["BIKERL_ROOT"] = str(ROOT)

import numpy as np  # noqa: E402

from src import config  # noqa: E402

# Shrink the experiment so it runs quickly
config.EXPECTED_FILE_COUNTS = {"202607": 5, "202608": 6}
config.EXPECTED_MONTH_ROWS = None
config.STATION_COUNTS = [5, 10, 20]
config.TABULAR_STATIONS = 5
config.TABULAR_EPISODES = 200
config.TABULAR_EVAL_EVERY = 50
config.DQN_EPISODES = 40
config.DQN_EVAL_EVERY = 20
config.DQN_LEARNING_STARTS = 300
config.DQN_BUFFER = 20_000
config.DQN_HIDDEN = 64
config.SEEDS = [0, 1]

from make_synthetic_data import make_synthetic  # noqa: E402
from scripts import (analyze_tradeoff, data_pipeline, run_baselines, summarize_results,  # noqa: E402
                     train_dqn, train_tabular, tune_threshold)
from src.data_io import load_condition  # noqa: E402
from src.env import BikeEnv, action_to_pair, n_actions, pair_to_action  # noqa: E402


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def check_action_encoding():
    for n in (2, 5, 30):
        seen = set()
        for a in range(1, n_actions(n)):
            src, dst = action_to_pair(a, n)
            assert src != dst and 0 <= src < n and 0 <= dst < n
            assert pair_to_action(src, dst, n) == a
            seen.add((src, dst))
        assert len(seen) == n * (n - 1)
        assert action_to_pair(0, n) is None
    print("  action encoding round-trips for n = 2, 5, 30")


def check_environment(data, action_mode="pairs"):
    """Inventory stays in bounds; bikes are conserved; unmet counts are consistent."""
    rng = np.random.default_rng(0)
    env = BikeEnv(data, split="train", feature_groups=("time", "weather", "flow"),
                  action_mode=action_mode)
    assert env.observation_space.shape[0] == env.obs_dim
    obs, _ = env.reset(options={"day": int(env.days[0])})
    assert obs.shape == (env.obs_dim,) and np.isfinite(obs).all()

    for day in env.days[:5]:
        obs, _ = env.reset(options={"day": int(day)})
        assert (env.inv == np.round(env.cap * 0.5)).all()
        done, steps = False, 0
        while not done:
            action = int(rng.integers(env.action_space.n))
            before = env.inv.sum()
            d = env.dep[env.day, env.t]
            a = env.arr[env.day, env.t]
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            steps += 1
            assert (env.inv >= 0).all() and (env.inv <= env.cap).all(), "inventory out of bounds"
            # conservation: moves only shuffle bikes; demand changes the total by served amounts
            served_dep = d.sum() - info["unmet_pickups"]
            served_arr = a.sum() - info["unmet_returns"]
            assert env.inv.sum() == before - served_dep + served_arr, "bikes not conserved"
            assert info["unmet_pickups"] <= d.sum() and info["unmet_returns"] <= a.sum()
            assert reward <= 0
            assert np.isfinite(obs).all()
        assert steps == config.BINS_PER_DAY
    print(f"  [{action_mode}] inventory bounds, bike conservation and episode length hold "
          f"for 5 random-policy days ({env.action_space.n} actions)")

    # No-op action never moves bikes
    env.reset(options={"day": int(env.days[0])})
    _, _, _, _, info = env.step(0)
    assert info["moved"] == 0
    print("  the no-op action moves nothing")


def check_flow_features(data):
    """Flow features: right shape, correct values, and no leakage from val/test days."""
    import datetime as dt

    env = BikeEnv(data, split="val", feature_groups=("flow",))
    S = env.S
    assert env.obs_dim == 2 * S and env.extra.shape == (62, 96, S)

    # 1. Values match a manual calculation for a weekday and a weekend day
    dates = [dt.date.fromisoformat(str(d)) for d in data["day_dates"]]
    weekend = np.array([d.weekday() >= 5 for d in dates])
    train = data["split_code"] == 0
    net = data["arrivals"].astype(float) - data["departures"].astype(float)
    cap = data["capacity"].astype(float)
    for kind in (False, True):
        profile = net[train & (weekend == kind)].mean(axis=0)          # [bins, stations]
        day = int(np.flatnonzero(weekend == kind)[0])
        for t in (10, 94):                                              # 94 is cut off at day end
            expected = profile[t:t + config.FLOW_HORIZON_BINS].sum(axis=0) / cap
            assert np.allclose(env.extra[day, t], expected, atol=1e-5), "flow value mismatch"

    # 2. Changing validation/test demand must not change the features (no leakage)
    mutated = dict(data)
    mutated["departures"] = data["departures"].copy()
    mutated["arrivals"] = data["arrivals"].copy()
    later = data["split_code"] != 0
    mutated["departures"][later] *= 5
    mutated["arrivals"][later] += 3
    env2 = BikeEnv(mutated, split="val", feature_groups=("flow",))
    assert np.allclose(env.extra, env2.extra), "flow features depend on val/test demand"

    # 3. Observation layout: inventory first, then flow
    obs, _ = env.reset(options={"day": int(env.days[0])})
    assert np.allclose(obs[:S], 0.5, atol=0.06) and np.isfinite(obs).all()
    print("  flow features: correct values, correct horizon cut-off, no leakage from val/test days")


def check_penalty_in_reward(data):
    """The same move costs exactly move_penalty * bikes moved / reward_scale more."""
    rewards = {}
    for penalty in (0.0, 0.7):
        env = BikeEnv(data, split="train", feature_groups=(), move_penalty=penalty)
        env.reset(options={"day": int(env.days[0])})
        _, rewards[penalty], _, _, info = env.step(pair_to_action(0, 1, env.S))
    assert info["moved"] > 0
    expected = 0.7 * info["moved"] / config.REWARD_SCALE
    assert np.isclose(rewards[0.0] - rewards[0.7], expected)
    print(f"  penalty enters the reward correctly ({info['moved']} bikes moved)")


def check_no_overwrite():
    """Existing results are never silently replaced."""
    import pandas as pd

    before = pd.read_csv(config.BASELINE_RESULTS_PATH)
    run_baselines.main(["--counts", "5"])  # deterministic re-run: rows kept unchanged
    after = pd.read_csv(config.BASELINE_RESULTS_PATH)
    assert before.equals(after), "re-running a deterministic baseline changed baselines.csv"
    try:  # same keys as an existing run: must refuse before training
        train_dqn.main(["--stations", "5", "--features", "full", "--seeds", "0",
                        "--action-mode", "ranked", "--episodes", "20", "--move-penalties", "0"])
    except FileExistsError:
        pass
    else:
        raise AssertionError("train_dqn replaced an existing model file")
    print("  existing results are kept: identical re-runs are no-ops, clashing runs refuse")


def check_per_day():
    """per_day.csv adds up to the summary rows (enables paired comparisons)."""
    import pandas as pd

    days = pd.read_csv(config.PER_DAY_PATH)
    runs = pd.concat([pd.read_csv(config.BASELINE_RESULTS_PATH), pd.read_csv(config.RUN_RESULTS_PATH)])
    keys = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed", "split"]
    totals = (days.groupby(keys)[["unmet", "demand", "bikes_moved"]].sum()
              .add_suffix("_day").reset_index())
    m = totals.merge(runs, on=keys)
    assert len(m) > 0
    assert (m["unmet_day"] == m["unmet_pickups"] + m["unmet_returns"]).all()
    assert (m["demand_day"] == m["demand"]).all() and (m["bikes_moved_day"] == m["bikes_moved"]).all()
    assert days.groupby(keys)["day"].nunique().eq(days.groupby(keys).size()).all()
    print(f"  per-day rows add up to the run totals ({len(m)} runs checked)")


def check_threshold_cutoff_types():
    """A station exactly at a cutoff is treated the same whatever the cutoff's float type."""
    from src.baselines import ThresholdPolicy

    obs = np.array([11 / 20, 1 / 20, 0.5], dtype=np.float32)  # fullest exactly 0.55, emptiest 0.05
    for low, high in [(0.1, 0.55), (0.05, 0.3)]:              # exactly at "too full", then "too empty"
        plain = ThresholdPolicy(3, low, high).act(obs)
        for kind in (np.float64, np.float32, float):
            assert ThresholdPolicy(3, kind(low), kind(high)).act(obs) == plain, (low, high, kind)
    assert ThresholdPolicy(3, 0.1, 0.55).act(obs) == 0, "a station AT the cutoff must not count as above it"
    print("  threshold rule: identical decisions for Python / NumPy float cutoffs at the exact boundary")


def check_threshold_grid():
    """The tuned rule is never worse than the hand-set rule on validation days."""
    import pandas as pd

    grid = pd.read_csv(config.THRESHOLD_GRID_PATH)
    n_settings = len(config.THRESHOLD_GRID_LOW) * len(config.THRESHOLD_GRID_HIGH)
    for n, g in grid.groupby("n_stations"):
        assert len(g) == n_settings and g["hand_set"].sum() == 1 and g["best"].sum() == 1
        assert g.loc[g["best"], "unmet_rate"].iloc[0] <= g.loc[g["hand_set"], "unmet_rate"].iloc[0]
        assert g.loc[g["best"], "on_front"].iloc[0]
        assert ((g["unmet_rate"] >= 0) & (g["unmet_rate"] <= 1)).all()
    # The hand-set setting in the grid reproduces the hand-set baseline exactly
    base = pd.read_csv(config.BASELINE_RESULTS_PATH)
    hand = base[(base["algorithm"] == "threshold") & (base["split"] == "val")
                & (base["move_penalty"] == config.MOVE_PENALTY)]
    m = grid[grid["hand_set"]].merge(hand, on="n_stations", suffixes=("", "_base"))
    assert np.allclose(m["unmet_rate"], m["unmet_rate_base"]) and (m["bikes_moved"] == m["bikes_moved_base"]).all()
    print("  threshold grid: tuned rule <= hand-set rule on validation; hand-set point matches baseline")


def main():
    banner(f"Synthetic project folder: {ROOT}")
    info = make_synthetic(config.RAW_DIR, config.GBFS_SNAPSHOT_PATH, config.WEATHER_CACHE_PATH)
    print("  created:", info)

    banner("1. Data pipeline")
    report = data_pipeline.main([])
    t = report["trips"]
    print(f"\n  rows in {t['rows_in']:,} -> out {t['rows_out']:,}")
    assert t["removed_nulls"] > 0 and t["removed_end_before_start"] >= 20
    assert t["removed_duplicates"] == 30, t["removed_duplicates"]
    assert t["removed_duration"] >= 55  # 40 short + 15 long (plus any unlucky natural ones)
    assert t["removed_outside_window"] > 0
    xw = report["stations"]["crosswalk"]
    assert xw["matched_by_code"] > 0 and xw["matched_by_name"] > 0 and xw["matched_by_coords"] > 0
    assert xw["unmatched"] == 2, xw["unmatched"]
    assert report["stations"]["nyc_filter"]["removed_non_nyc"] == 3
    print("  cleaning counts and all three crosswalk methods behave as designed")

    data5 = load_condition(config.condition_path(5))
    assert data5["departures"].shape == (62, 96, 5)
    assert sorted(set(data5["split_code"].tolist())) == [0, 1, 2]
    assert (data5["split_code"] == 0).sum() == 43 and (data5["split_code"] == 2).sum() == 10
    print("  saved arrays: shape (62, 96, 5), split 43/9/10 days")

    banner("2. Simulator checks")
    check_action_encoding()
    check_threshold_cutoff_types()
    check_environment(data5)
    check_environment(data5, "ranked")
    check_flow_features(data5)

    banner("3. Baselines")
    run_baselines.main([])

    banner("4. Tabular Q-learning (5 stations)")
    train_tabular.main([])

    banner("5. DQN")
    train_dqn.main(["--stations", "5", "--features", "full", "no_flow", "inventory_only", "--seeds", "0"])
    train_dqn.main(["--stations", "20", "--features", "full", "--seeds", "0"])
    train_dqn.main(["--stations", "20", "--features", "full", "--seeds", "0", "--action-mode", "ranked"])
    train_tabular.main(["--seeds", "0", "--action-mode", "ranked"])

    banner("6. Move-penalty sweep")
    sweep = ["--move-penalties", "0", "0.5"]
    run_baselines.main(["--counts", "5"] + sweep)
    train_dqn.main(["--stations", "5", "--features", "full", "--seeds", "0",
                    "--action-mode", "ranked", "--episodes", "20"] + sweep)
    for p in ("pen0", "pen0.5"):
        assert (config.MODELS_DIR / f"dqn_ranked_5st_full_{p}_rew_seed0.pt").exists()
    check_penalty_in_reward(data5)
    check_no_overwrite()
    check_per_day()

    banner("7. Threshold tuning and trade-off analysis")
    tune_threshold.main([])
    check_threshold_grid()
    analyze_tradeoff.main(["--stations", "5", "--split", "val"])
    tune_threshold.main(["--evaluate-test"])
    analyze_tradeoff.main(["--stations", "5", "--split", "test"])
    for f in ("tradeoff_5st_val.png", "tradeoff_5st_test.png"):
        assert (config.FIGURES_DIR / f).exists()
    assert (config.RESULTS_DIR / "paired_5st_test.csv").exists()
    selection = (config.RESULTS_DIR / "selection.json").read_text()
    analyze_tradeoff.main(["--stations", "5", "--split", "test", "--penalty", "0"])  # sensitivity
    assert (config.RESULTS_DIR / "paired_5st_test_pen0.csv").exists()
    assert (config.RESULTS_DIR / "selection.json").read_text() == selection, "selection changed"
    try:  # the penalty choice is frozen once made
        analyze_tradeoff.main(["--stations", "5", "--split", "val"])
    except FileExistsError:
        pass
    else:
        raise AssertionError("analyze_tradeoff re-chose the penalty without --overwrite")
    print("  tuning, test evaluation and paired comparison ran; the penalty choice is frozen")

    banner("8. Summary")
    summary = summarize_results.main([])
    assert (config.FIGURES_DIR / "unmet_by_policy.png").exists()
    assert (config.FIGURES_DIR / "learning_curves.png").exists()
    assert (config.FIGURES_DIR / "penalty_sweep.png").exists()
    assert {"no_move", "threshold", "tabular_q", "dqn", "dqn_ranked", "tabular_q_ranked"} <= set(summary["algorithm"])
    ranked5 = summary[(summary["algorithm"] == "dqn_ranked") & (summary["n_stations"] == 5)
                      & (summary["features"] == "full")]
    assert set(ranked5["move_penalty"]) == {0.0, 0.5}, ranked5
    # Baselines do not learn: the penalty changes their reward but not their unmet rate
    thr = summary[(summary["algorithm"] == "threshold") & (summary["n_stations"] == 5)]
    assert thr["unmet_rate_mean"].nunique() == 1 and thr["reward_per_day_mean"].nunique() > 1
    print("  penalty sweep: separate rows and model files per penalty; baselines behave as expected")

    banner("SMOKE TEST PASSED")
    print(f"Outputs are in {ROOT}")


if __name__ == "__main__":
    main()
