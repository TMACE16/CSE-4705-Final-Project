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


def _run_day(env, actions_or_policy, day, seed=0):
    """Replay one day; returns per-step (action, reward, info, inventory) records."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(options={"day": int(day)})
    out, done = [], False
    while not done:
        if callable(actions_or_policy):
            a = actions_or_policy(obs)
        else:
            a = int(rng.integers(env.action_space.n))
        obs, r, term, trunc, info = env.step(a)
        out.append((a, r, info, env.inv.copy()))
        done = term or trunc
    return out


def check_travel_off_equals_infinite_speed(data):
    """Speed = inf with distance cost off must reproduce the instant-move simulator exactly."""
    for mode in ("pairs", "ranked"):
        off = BikeEnv(data, "train", feature_groups=(), action_mode=mode)
        inf = BikeEnv(data, "train", feature_groups=(), action_mode=mode,
                      travel_speed_kmh=float("inf"), distance_cost=False)
        assert not off.travel and off.obs_dim == off.S and inf.obs_dim == 2 * inf.S
        assert (inf.delay == 0).all()
        for day in off.days[:5]:
            a, b = _run_day(off, None, day, seed=int(day)), _run_day(inf, None, day, seed=int(day))
            for (a1, r1, i1, inv1), (a2, r2, i2, inv2) in zip(a, b):
                assert a1 == a2 and np.isclose(r1, r2) and (inv1 == inv2).all()
                for k in ("unmet_pickups", "unmet_returns", "moved", "demand"):
                    assert i1[k] == i2[k], (mode, day, k)
                assert i2["in_transit"] == 0 and i2["arrivals_blocked"] == 0
    print("  travel off = travel at infinite speed (no distance cost): identical steps, pairs and ranked")


def check_travel_conservation(data):
    """Bikes at stations + bikes in transit change only through served demand; bounds hold."""
    for speed in (1.0, 10.0):
        env = BikeEnv(data, "train", feature_groups=("time", "flow"), action_mode="pairs",
                      travel_speed_kmh=speed, distance_cost=True)
        assert env.travel and env.distance_cost and env.obs_dim == 2 * env.S + 9 + env.S
        assert (env.delay[~np.eye(env.S, dtype=bool)] >= 1).all()
        rng = np.random.default_rng(1)
        for day in env.days[:5]:
            obs, _ = env.reset(options={"day": int(day)})
            assert env.incoming().sum() == 0
            done = False
            while not done:
                before = env.inv.sum() + env.incoming().sum()
                d, a = env.dep[env.day, env.t], env.arr[env.day, env.t]
                obs, r, term, trunc, info = env.step(int(rng.integers(env.action_space.n)))
                done = term or trunc
                after = env.inv.sum() + env.incoming().sum()
                served = (a.sum() - info["unmet_returns"]) - (d.sum() - info["unmet_pickups"])
                assert after == before + served, "bikes not conserved with travel time"
                assert (env.inv >= 0).all() and (env.inv <= env.cap).all()
                assert np.allclose(obs[env.S: 2 * env.S], env.incoming() / env.cap, atol=1e-6)
                assert np.isfinite(obs).all() and r <= 0
            assert info["dropped_in_transit"] == info["in_transit"] == env.incoming().sum()
    print("  travel time: bikes conserved (stations + in transit), bounds hold, end-of-day drops counted")


def check_travel_waiting_and_cost(data):
    """Bikes reaching a full station wait and dock later; distance scales the move cost."""
    quiet = dict(data)
    quiet["departures"] = np.zeros_like(data["departures"])
    quiet["arrivals"] = np.zeros_like(data["arrivals"])
    env = BikeEnv(quiet, "train", feature_groups=(), action_mode="pairs", travel_speed_kmh=1.0,
                  distance_cost=True)
    src, dst = 0, 1
    delay = int(env.delay[src, dst])
    assert delay >= 2
    env.reset(options={"day": int(env.days[0])})
    _, r_move, _, _, info = env.step(pair_to_action(src, dst, env.S))
    moved = info["moved"]
    assert moved == config.MOVE_SIZE and env.incoming()[dst] == moved
    expected_cost = config.MOVE_PENALTY * moved * env.cost_scale[src, dst]
    assert np.isclose(-r_move * config.REWARD_SCALE, expected_cost), "distance-scaled cost"
    env.inv[dst] = env.cap[dst]           # destination fills up before the bikes arrive
    blocked = 0
    for _ in range(delay):                # moved at step 0, due at the start of step `delay`
        _, _, _, _, info = env.step(0)
        blocked += info["arrivals_blocked"]
    assert blocked == moved and env.waiting[dst] == moved and env.inv[dst] == env.cap[dst]
    env.inv[dst] -= 3                     # space opens: 3 waiting bikes dock next step
    _, _, _, _, info = env.step(0)
    assert env.waiting[dst] == moved - 3 and env.inv[dst] == env.cap[dst]
    assert info["arrivals_blocked"] == 0  # bikes that already waited are not counted twice
    # Dispatch counts bikes already heading to the destination
    env2 = BikeEnv(quiet, "train", feature_groups=(), action_mode="pairs", travel_speed_kmh=1.0)
    env2.reset(options={"day": int(env2.days[0])})
    env2.inv[dst] = env2.cap[dst] - config.MOVE_SIZE - 2
    _, _, _, _, i1 = env2.step(pair_to_action(src, dst, env2.S))
    _, _, _, _, i2 = env2.step(pair_to_action(src, dst, env2.S))
    assert i1["moved"] == config.MOVE_SIZE and i2["moved"] == 2
    print(f"  travel time: full destination -> bikes wait ({moved} counted once), dock when space "
          "opens; dispatch counts bikes on their way; move cost scales with distance")


def check_rules_count_incoming():
    """use_incoming=False leaves the rules exactly as before; True adds bikes on their way."""
    from src.baselines import MoveEveryStepPolicy, ThresholdPolicy

    inv = np.array([0.9, 0.1, 0.5], dtype=np.float32)
    inc = np.array([0.0, 0.3, 0.0], dtype=np.float32)   # station 1 has bikes on their way
    obs = np.concatenate([inv, inc])
    assert ThresholdPolicy(3).act(obs) == ThresholdPolicy(3).act(inv) == pair_to_action(0, 1, 3)
    assert ThresholdPolicy(3, use_incoming=True).act(obs) == 0          # 0.1 + 0.3 is not "too empty"
    assert MoveEveryStepPolicy(3, use_incoming=True).act(obs) == pair_to_action(0, 1, 3)
    obs2 = np.concatenate([inv, np.array([0.0, 0.5, 0.0], dtype=np.float32)])
    assert MoveEveryStepPolicy(3, use_incoming=True).act(obs2) == pair_to_action(0, 2, 3)
    print("  rules: unchanged by default; with use_incoming they count bikes on their way")


def check_write_guard():
    """This copy refuses to write anywhere outside results_traveltime/."""
    import pandas as pd

    from src.utils import append_results, check_new_file

    outside = config.PROJECT_ROOT / "results" / "should_not_exist.csv"
    for fn in (lambda: append_results(pd.DataFrame({"a": [1]}), outside, ["a"]),
               lambda: check_new_file(outside)):
        try:
            fn()
        except PermissionError:
            continue
        raise AssertionError("wrote outside results_traveltime/")
    assert not outside.exists()
    print("  write guard: refuses to write outside results_traveltime/")


def run_travel_scripts():
    """Every script with travel time on, into its own results folder."""
    import pandas as pd

    no_travel_dir = config.RESULTS_DIR
    before = sorted(p.name for p in no_travel_dir.rglob("*"))
    config.use_travel_setting(15.0)
    analyze_tradeoff.SELECTION_PATH = config.RESULTS_DIR / "selection.json"
    try:
        assert config.RESULTS_DIR.name == "speed15"
        run_baselines.main(["--counts", "5", "--splits", "val"])
        tune_threshold.main(["--counts", "5"])
        train_dqn.main(["--stations", "5", "--features", "full", "--seeds", "0", "--action-mode",
                        "ranked", "--episodes", "20", "--move-penalties", "0.1", "50"])
        analyze_tradeoff.main(["--stations", "5", "--split", "val"])
        run_baselines.main(["--counts", "5", "--splits", "test"])
        tune_threshold.main(["--counts", "5", "--evaluate-test"])
        analyze_tradeoff.main(["--stations", "5", "--split", "test"])
        R = config.RESULTS_DIR
        for f in ("ASSUMPTIONS.txt", "baselines.csv", "runs.csv", "per_day.csv", "threshold_grid.csv",
                  "threshold_tuned_test.csv", "selection.json", "paired_5st_test.csv",
                  "figures/tradeoff_5st_test.png"):
            assert (R / f).exists(), f
        for f in ("baselines.csv", "runs.csv", "threshold_grid.csv", "paired_5st_test.csv"):
            t = pd.read_csv(R / f)
            assert (t["assumed_travel_speed_kmh"] == 15.0).all(), f
        runs = pd.read_csv(R / "runs.csv")
        assert {"arrivals_blocked", "dropped_in_transit", "move_cost"} <= set(runs.columns)
        assert "ASSUMED" in (R / "ASSUMPTIONS.txt").read_text()
        # Sanity: a very high penalty pushes the agent toward no-move
        val = runs[runs["split"] == "val"].set_index("move_penalty")
        assert val.loc[50.0, "bikes_moved"] <= val.loc[0.1, "bikes_moved"], val[["bikes_moved"]]
        print(f"  high penalty: moved {val.loc[50.0, 'bikes_moved']} (pen 50) vs "
              f"{val.loc[0.1, 'bikes_moved']} (pen 0.1), noop share {val.loc[50.0, 'noop_share']:.2f}")
    finally:
        config.use_travel_setting(None)
        analyze_tradeoff.SELECTION_PATH = config.RESULTS_DIR / "selection.json"
    assert sorted(p.name for p in no_travel_dir.rglob("*")) == before, "no_travel folder was touched"
    print("  travel scripts: all ran into results_traveltime/speed15/, every table stamped with the "
          "ASSUMED speed; the no-travel folder was not touched")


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

    banner("9. Travel-time extension (off by default)")
    assert config.TRAVEL_SPEED_KMH is None and not config.DISTANCE_COST, "travel time must be off by default"
    assert config.RESULTS_DIR.parent.name == "results_traveltime"
    check_travel_off_equals_infinite_speed(data5)
    check_travel_conservation(data5)
    check_travel_waiting_and_cost(data5)
    check_rules_count_incoming()
    check_write_guard()
    run_travel_scripts()

    banner("SMOKE TEST PASSED")
    print(f"Outputs are in {ROOT}")


if __name__ == "__main__":
    main()
