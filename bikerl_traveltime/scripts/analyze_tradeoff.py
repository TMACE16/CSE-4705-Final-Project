"""
analyze_tradeoff.py

Unmet demand vs bikes moved: the tuned threshold rule's trade-off curve, the
hand-set rule, no-move, the move-every-step control, and the ranked DQN at every
move penalty (mean and std over seeds), plus a paired per-day comparison of the
chosen agent against the tuned rule at matched bikes moved.

Two steps, so that every choice is made on validation days:

    python -m scripts.analyze_tradeoff --split val
        Validation table and figure. Chooses the move penalty (lowest validation
        unmet rate among penalties whose mean validation bikes moved is no more
        than the hand-set rule's) and saves it in results/selection.json.

    python -m scripts.analyze_tradeoff --split test
        Final report on test days. Reads the penalty from selection.json and
        picks the matched rule setting from VALIDATION bikes moved; test numbers
        are only reported, never used to choose anything.

Needs: run_baselines, tune_threshold (and tune_threshold --evaluate-test for
--split test), and the train_dqn penalty sweep.
"""

import argparse
import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.utils import ASSUMPTION_NOTE, assumption_columns, check_new_file, read_results

AGENT = {"algorithm": "dqn_ranked", "features": "full", "select_by": "val_reward"}
SELECTION_PATH = config.RESULTS_DIR / "selection.json"
N_BOOT = 10_000


def setting_label() -> str:
    """Short label for titles: the travel setting, marked as an assumption."""
    if config.TRAVEL_SPEED_KMH is None:
        return "instant moves"
    return (f"travel time at ASSUMED {config.TRAVEL_SPEED_KMH:g} km/h"
            + (", distance cost" if config.DISTANCE_COST else ""))


def load_tables(n, split):
    """Baselines, agent sweep rows and the rule grid/curve for one station count and split."""
    base = read_results(config.BASELINE_RESULTS_PATH)
    base = base[(base["n_stations"] == n) & (base["split"] == split)]
    base = base[base["move_penalty"] == config.MOVE_PENALTY]  # rule unmet rates ignore the penalty
    runs = read_results(config.RUN_RESULTS_PATH)
    agent = runs[(runs["n_stations"] == n) & (runs["split"] == split)
                 & (runs["algorithm"] == AGENT["algorithm"]) & (runs["features"] == AGENT["features"])
                 & (runs["select_by"] == AGENT["select_by"])]
    old_agent = runs[(runs["n_stations"] == n) & (runs["split"] == split)
                     & (runs["algorithm"] == AGENT["algorithm"])
                     & (runs["features"] == AGENT["features"]) & (runs["select_by"] == "val_unmet")]
    grid = pd.read_csv(config.THRESHOLD_GRID_PATH)
    grid = grid[grid["n_stations"] == n]
    if split == "test":
        curve = pd.read_csv(config.THRESHOLD_TEST_PATH)
        curve = curve[curve["n_stations"] == n]
    else:
        curve = grid[grid["on_front"]]
    return base, agent, old_agent, grid, curve.sort_values("bikes_moved")


def agent_by_penalty(agent):
    g = agent.groupby("move_penalty").agg(
        n_seeds=("seed", "nunique"),
        unmet_rate_mean=("unmet_rate", "mean"), unmet_rate_std=("unmet_rate", "std"),
        bikes_moved_mean=("bikes_moved", "mean"), bikes_moved_std=("bikes_moved", "std"),
        noop_share_mean=("noop_share", "mean"),
    ).reset_index()
    return g.fillna({"unmet_rate_std": 0.0, "bikes_moved_std": 0.0})


def results_table(base, agent, old_agent, curve):
    """Plain table: one row per policy (agents: mean and std over seeds)."""
    rows = []
    names = {"no_move": "no-move", "threshold": "hand-set rule (0.2/0.8)",
             "threshold_tuned": None, "move_every_step": "move-every-step"}
    for algo, label in names.items():
        r = base[base["algorithm"] == algo]
        if r.empty:
            continue
        r = r.iloc[0]
        if algo == "threshold_tuned":
            label = f"tuned rule (best, {r['features']})"
        rows.append({"policy": label, "seeds": 1, "unmet_rate_%": 100 * r["unmet_rate"],
                     "unmet_std_%": 0.0, "bikes_moved": r["bikes_moved"], "moved_std": 0.0})
    if not old_agent.empty:
        rows.append({"policy": "DQN ranked, pen 0.05, old checkpoint rule",
                     "seeds": old_agent["seed"].nunique(),
                     "unmet_rate_%": 100 * old_agent["unmet_rate"].mean(),
                     "unmet_std_%": 100 * old_agent["unmet_rate"].std(ddof=1),
                     "bikes_moved": old_agent["bikes_moved"].mean(),
                     "moved_std": old_agent["bikes_moved"].std(ddof=1)})
    for _, r in agent_by_penalty(agent).iterrows():
        rows.append({"policy": f"DQN ranked, pen {r['move_penalty']:g}", "seeds": int(r["n_seeds"]),
                     "unmet_rate_%": 100 * r["unmet_rate_mean"], "unmet_std_%": 100 * r["unmet_rate_std"],
                     "bikes_moved": r["bikes_moved_mean"], "moved_std": r["bikes_moved_std"]})
    for _, r in curve.iterrows():
        rows.append({"policy": f"  rule curve low{r['low']:g}_high{r['high']:g}", "seeds": 1,
                     "unmet_rate_%": 100 * r["unmet_rate"], "unmet_std_%": 0.0,
                     "bikes_moved": r["bikes_moved"], "moved_std": 0.0})
    return pd.DataFrame(rows)


def plot(n, split, base, agent, old_agent, grid, curve, out_path, chosen=None):
    days = "validation" if split == "val" else "test"
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if split == "val":
        ax.scatter(grid["bikes_moved"], grid["unmet_rate"] * 100, s=10, color="0.8",
                   label="rule grid (all settings)")
    ax.plot(curve["bikes_moved"], curve["unmet_rate"] * 100, "-s", color="tab:blue", ms=4,
            label="tuned rule: trade-off curve")
    marks = {"no_move": ("X", "black", "no-move"), "threshold": ("D", "tab:orange", "hand-set rule"),
             "threshold_tuned": ("*", "tab:blue", "tuned rule (best)"),
             "move_every_step": ("P", "tab:red", "move every step")}
    for algo, (m, c, label) in marks.items():
        r = base[base["algorithm"] == algo]
        if not r.empty:
            ax.scatter(r["bikes_moved"], r["unmet_rate"] * 100, marker=m, s=110, color=c,
                       zorder=5, label=label)
    g = agent_by_penalty(agent)
    ax.errorbar(g["bikes_moved_mean"], g["unmet_rate_mean"] * 100, xerr=g["bikes_moved_std"],
                yerr=g["unmet_rate_std"] * 100, fmt="o-", color="tab:green", capsize=3,
                label="ranked DQN (mean ± std over seeds)")
    for _, r in g.iterrows():
        bold = chosen is not None and np.isclose(r["move_penalty"], chosen)
        ax.annotate(f"pen {r['move_penalty']:g}" + (" (chosen)" if bold else ""),
                    (r["bikes_moved_mean"], r["unmet_rate_mean"] * 100), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, fontweight="bold" if bold else "normal")
    if not old_agent.empty:
        ax.scatter(old_agent["bikes_moved"].mean(), old_agent["unmet_rate"].mean() * 100,
                   marker="o", facecolors="none", edgecolors="tab:green", s=90,
                   label="ranked DQN, pen 0.05, old checkpoint rule")
    ax.set_xlabel(f"Bikes moved over the {days} days")
    ax.set_ylabel("Unmet demand (% of events)")
    ax.set_title(f"Unmet demand vs bikes moved, {n} stations, {days} days\n({setting_label()})",
                 fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def choose_penalty(n, base, agent):
    """Validation-only rule: lowest unmet among penalties moving no more than the hand-set rule."""
    g = agent_by_penalty(agent)
    if g.empty:
        raise ValueError("No sweep results for the agent. Run the train_dqn penalty sweep first.")
    budget = float(base.loc[base["algorithm"] == "threshold", "bikes_moved"].iloc[0])
    within = g[g["bikes_moved_mean"] <= budget]
    if within.empty:
        print(f"  WARNING: no penalty moves <= {budget:.0f} bikes on validation days; "
              "choosing the penalty that moves the fewest bikes")
        chosen = g.sort_values("bikes_moved_mean").iloc[0]
    else:
        chosen = within.sort_values("unmet_rate_mean").iloc[0]
    return {"n_stations": n, "chosen_penalty": float(chosen["move_penalty"]),
            "rule": "lowest validation unmet rate among penalties whose mean validation "
                    "bikes moved <= the hand-set threshold rule's",
            "hand_set_val_bikes_moved": budget, "budget_met": not within.empty,
            "val_table": g.to_dict(orient="records"),
            "chosen_at": datetime.now().isoformat(timespec="seconds")}


def matched_setting(n, penalty):
    """Rule setting on the validation trade-off curve whose validation bikes moved is closest to the agent's."""
    runs = read_results(config.RUN_RESULTS_PATH)
    val = runs[(runs["n_stations"] == n) & (runs["split"] == "val")
               & (runs["algorithm"] == AGENT["algorithm"]) & (runs["features"] == AGENT["features"])
               & (runs["select_by"] == AGENT["select_by"]) & np.isclose(runs["move_penalty"], penalty)]
    target = val["bikes_moved"].mean()
    grid = pd.read_csv(config.THRESHOLD_GRID_PATH)
    front = grid[(grid["n_stations"] == n) & grid["on_front"]]
    r = front.iloc[(front["bikes_moved"] - target).abs().argsort().iloc[0]]
    return f"low{r['low']:g}_high{r['high']:g}", target, float(r["bikes_moved"])


def paired_comparison(n, penalty, rule_features, rule_algo, label):
    """Per test day: agent unmet rate (mean over seeds) minus the rule's. Negative = agent better."""
    days = read_results(config.PER_DAY_PATH)
    days = days[(days["n_stations"] == n) & (days["split"] == "test")]
    a = days[(days["algorithm"] == AGENT["algorithm"]) & (days["features"] == AGENT["features"])
             & (days["select_by"] == AGENT["select_by"]) & np.isclose(days["move_penalty"], penalty)]
    r = days[(days["algorithm"] == rule_algo) & (days["features"] == rule_features)]
    if a.empty or r.empty:
        print(f"  {label}: missing per-day rows (agent {len(a)}, rule {len(r)})")
        return None
    a_day = a.groupby("day").agg(agent=("unmet_rate", "mean"), agent_moved=("bikes_moved", "mean"))
    r_day = r.groupby("day").agg(rule=("unmet_rate", "mean"), rule_moved=("bikes_moved", "mean"))
    both = a_day.join(r_day, how="inner")
    d = (both["agent"] - both["rule"]).to_numpy() * 100
    rng = np.random.default_rng(0)
    boot = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"\n  {label}: rule {rule_features}, {len(d)} test days, agent = mean of "
          f"{a['seed'].nunique()} seeds")
    print(f"    bikes moved per day: agent {both['agent_moved'].mean():.0f}, "
          f"rule {both['rule_moved'].mean():.0f}")
    print(f"    unmet rate difference (agent - rule), percentage points: mean {d.mean():+.3f}, "
          f"bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"    agent better on {(d < 0).sum()} of {len(d)} days, worse on {(d > 0).sum()}")
    print("    per day:", " ".join(f"{x:+.2f}" for x in d))
    return {"label": label, "rule": rule_features, "n_days": len(d), "mean_diff_pp": d.mean(),
            "ci_low": lo, "ci_high": hi, "agent_better_days": int((d < 0).sum())}


def main(argv=None):
    p = argparse.ArgumentParser(description="Unmet demand vs bikes moved trade-off.")
    p.add_argument("--stations", type=int, default=30)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--overwrite", action="store_true", help="allow re-choosing the penalty")
    p.add_argument("--penalty", type=float, default=None,
                   help="report-only sensitivity check (--split test): paired comparison for "
                        "this penalty instead of the chosen one. Never changes selection.json "
                        "and writes only paired_<n>st_test_pen<p>.csv")
    args = p.parse_args(argv)
    n, split = args.stations, args.split
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if args.penalty is not None:
        if split != "test":
            raise ValueError("--penalty is a report-only check; use it with --split test")
        out_path = config.RESULTS_DIR / f"paired_{n}st_test_pen{args.penalty:g}.csv"
        check_new_file(out_path, args.overwrite)
        rule, agent_val_moved, rule_val_moved = matched_setting(n, args.penalty)
        print(f"Sensitivity check (not the chosen penalty): agent penalty {args.penalty:g}, "
              f"test days")
        print(f"  matched on VALIDATION bikes moved: agent {agent_val_moved:.0f}, "
              f"rule {rule} {rule_val_moved:.0f}")
        out = [paired_comparison(n, args.penalty, rule, "threshold_curve",
                                 "vs tuned rule at matched moves")]
        hand = "low{:g}_high{:g}".format(config.THRESHOLD_LOW, config.THRESHOLD_HIGH)
        out.append(paired_comparison(n, args.penalty, hand, "threshold_curve",
                                     "vs hand-set rule"))
        pd.DataFrame([o for o in out if o]).assign(**assumption_columns()).to_csv(
            out_path, index=False)
        print(f"\nSaved {out_path}")
        return

    base, agent, old_agent, grid, curve = load_tables(n, split)
    chosen = None
    if split == "val":
        sel = choose_penalty(n, base, agent)
        chosen = sel["chosen_penalty"]
        check_new_file(SELECTION_PATH, args.overwrite)
        sel.update({"setting": setting_label(), **assumption_columns(), "note": ASSUMPTION_NOTE})
        SELECTION_PATH.write_text(json.dumps(sel, indent=2, default=float))
        print(f"Chosen penalty (validation days): {chosen:g}  -> saved to {SELECTION_PATH}")
    elif SELECTION_PATH.exists():
        chosen = json.loads(SELECTION_PATH.read_text())["chosen_penalty"]

    table = results_table(base, agent, old_agent, curve)
    with pd.option_context("display.width", 160):
        print(f"\n{n} stations, {split} days\n" + table.round(3).to_string(index=False))
    out = config.FIGURES_DIR / f"tradeoff_{n}st_{split}.png"
    plot(n, split, base, agent, old_agent, grid, curve, out, chosen)
    table.assign(**assumption_columns()).to_csv(
        config.RESULTS_DIR / f"tradeoff_{n}st_{split}.csv", index=False)
    print(f"\nSaved {out}")

    if split == "test":
        if chosen is None:
            raise FileNotFoundError("Run with --split val first to choose the penalty.")
        rule, agent_val_moved, rule_val_moved = matched_setting(n, chosen)
        print(f"\nPaired per-day comparison, test days, agent penalty {chosen:g}")
        print(f"  matched on VALIDATION bikes moved: agent {agent_val_moved:.0f}, "
              f"rule {rule} {rule_val_moved:.0f}")
        out = [paired_comparison(n, chosen, rule, "threshold_curve", "vs tuned rule at matched moves")]
        best = base[base["algorithm"] == "threshold_tuned"]
        if not best.empty:
            out.append(paired_comparison(n, chosen, best.iloc[0]["features"], "threshold_tuned",
                                         "vs best tuned rule"))
        pd.DataFrame([o for o in out if o]).assign(**assumption_columns()).to_csv(
            config.RESULTS_DIR / f"paired_{n}st_test.csv", index=False)


if __name__ == "__main__":
    main()
