"""
summarize_results.py

Combine baseline and agent results into a mean +/- std table (per station
count and move penalty, on the TEST days) and draw figures for the presentation:
  - unmet-demand rate by policy and station count
  - validation learning curves
  - penalty sweep (unmet rate and bikes moved vs move penalty), only when
    results exist for more than one penalty

    python -m scripts.summarize_results
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.utils import read_results

GROUP_COLS = ["n_stations", "algorithm", "features", "move_penalty", "select_by"]
SWEEP_BASELINES = ("no_move", "threshold")
OTHER_BASELINES = ("random", "move_every_step")


def build_summary(split="test") -> pd.DataFrame:
    """
    Rows: (n_stations, algorithm, features, move_penalty, select_by).
    Columns: seeds, then unmet rate and bikes moved side by side (mean and std
    over seeds), then the no-op share and reward.
    """
    frames = []
    for path in (config.BASELINE_RESULTS_PATH, config.RUN_RESULTS_PATH):
        if path.exists():
            frames.append(read_results(path))
    if not frames:
        raise FileNotFoundError("No results found. Run run_baselines / train_* first.")
    runs = pd.concat(frames, ignore_index=True)
    runs = runs[runs["split"] == split]
    grouped = runs.groupby(GROUP_COLS)
    summary = grouped.agg(
        n_seeds=("seed", "nunique"),
        unmet_rate_mean=("unmet_rate", "mean"),
        unmet_rate_std=("unmet_rate", "std"),
        bikes_moved_mean=("bikes_moved", "mean"),
        bikes_moved_std=("bikes_moved", "std"),
        noop_share_mean=("noop_share", "mean"),
        reward_per_day_mean=("mean_reward_per_day", "mean"),
    ).reset_index()
    for col in ("unmet_rate_std", "bikes_moved_std"):
        summary[col] = summary[col].fillna(0.0)
    return summary.sort_values(["n_stations", "move_penalty", "unmet_rate_mean"])


def run_label(algo, feat, pen, select_by, show_penalty):
    """Bar / legend label; '(rew)' marks checkpoints chosen by validation reward."""
    label = f"{algo}\n({feat})" if algo.startswith(("dqn", "tabular_q")) else algo
    if select_by == "val_reward":
        label += " (rew)"
    return f"{label}\npen {pen:g}" if show_penalty else label


def plot_unmet_by_policy(summary, out_path, split="test"):
    counts = sorted(summary["n_stations"].unique())
    show_penalty = summary["move_penalty"].nunique() > 1
    fig, axes = plt.subplots(1, len(counts), figsize=(4.2 * len(counts), 4), squeeze=False)
    for ax, n in zip(axes[0], counts):
        sub = summary[summary["n_stations"] == n]
        labels = [run_label(a, f, p, s, show_penalty) for a, f, p, s in
                  zip(sub["algorithm"], sub["features"], sub["move_penalty"], sub["select_by"])]
        ax.bar(range(len(sub)), sub["unmet_rate_mean"] * 100,
               yerr=sub["unmet_rate_std"] * 100, capsize=3)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{n} stations")
        ax.set_ylabel("Unmet demand (% of events)")
    days = "validation" if split == "val" else "held-out test"
    fig.suptitle(f"Unmet demand on {days} days (mean, error bars = std over seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learning_curves(out_path):
    if not config.CURVES_PATH.exists():
        return False
    curves = read_results(config.CURVES_PATH)
    show_penalty = curves["move_penalty"].nunique() > 1
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (algo, n, feat, pen, sel), g in curves.groupby(["algorithm", "n_stations", "features",
                                                        "move_penalty", "select_by"]):
        mean = g.groupby("episode")["val_unmet_rate"].mean() * 100
        label = (f"{algo} {n}st ({feat})" + (" (rew)" if sel == "val_reward" else "")
                 + (f" pen {pen:g}" if show_penalty else ""))
        ax.plot(mean.index, mean.values, marker="o", label=label)
    ax.set_xlabel("Training episodes (days replayed)")
    ax.set_ylabel("Validation unmet demand (%)")
    ax.set_title("Learning curves (mean over seeds)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_penalty_sweep(summary, out_path, split="test"):
    """
    For every station count with results at 2+ penalties: unmet rate (top row)
    and bikes moved (bottom row) against the move penalty, one line per
    agent/feature/checkpoint-rule condition, with the no-move and threshold
    baselines for reference. Returns False (no figure) if there is no sweep to show.
    """
    days = "validation" if split == "val" else "test"
    counts = [n for n in sorted(summary["n_stations"].unique())
              if summary.loc[summary["n_stations"] == n, "move_penalty"].nunique() > 1]
    if not counts:
        return False
    fig, axes = plt.subplots(2, len(counts), figsize=(4.8 * len(counts), 7.5),
                             squeeze=False, sharex="col")
    for col, n in enumerate(counts):
        sub = summary[summary["n_stations"] == n]
        for (algo, feat, sel), g in sub.groupby(["algorithm", "features", "select_by"]):
            if algo in OTHER_BASELINES:
                continue  # random / move-every-step would only clutter the plot
            if algo not in SWEEP_BASELINES and g["move_penalty"].nunique() < 2:
                continue  # an agent trained at a single penalty is not part of a sweep
            g = g.sort_values("move_penalty")
            style = "--" if algo in SWEEP_BASELINES else "-o"
            label = (algo if algo in SWEEP_BASELINES
                     else f"{algo} ({feat})" + (" (rew)" if sel == "val_reward" else ""))
            axes[0, col].errorbar(g["move_penalty"], g["unmet_rate_mean"] * 100,
                                  yerr=g["unmet_rate_std"] * 100, fmt=style, capsize=3,
                                  label=label)
            axes[1, col].plot(g["move_penalty"], g["bikes_moved_mean"], style, label=label)
        axes[0, col].set_title(f"{n} stations")
        axes[0, col].set_ylabel(f"Unmet demand on {days} days (%)")
        axes[1, col].set_ylabel(f"Bikes moved on {days} days")
        axes[1, col].set_xlabel("Move penalty (unmet events per bike moved)")
        axes[0, col].legend(fontsize=7)
    fig.suptitle("Effect of the move penalty (mean over seeds, error bars = std)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description="Summarize results.")
    p.add_argument("--split", choices=["val", "test"], default="test",
                   help="use 'val' while choosing settings; 'test' only for the final report")
    args = p.parse_args(argv)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_summary(args.split)
    out_csv = config.RESULTS_DIR / f"summary_{args.split}.csv"
    summary.to_csv(out_csv, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(4).to_string(index=False))
    suffix = "" if args.split == "test" else "_val"
    plot_unmet_by_policy(summary, config.FIGURES_DIR / f"unmet_by_policy{suffix}.png", args.split)
    made_curves = plot_learning_curves(config.FIGURES_DIR / "learning_curves.png")
    made_sweep = plot_penalty_sweep(summary, config.FIGURES_DIR / f"penalty_sweep{suffix}.png",
                                    args.split)
    print(f"\nSaved {out_csv} and figures in {config.FIGURES_DIR}"
          + ("" if made_curves else " (no learning curves yet)")
          + (" including penalty_sweep.png" if made_sweep else ""))
    return summary


if __name__ == "__main__":
    main()
