"""Small shared helpers: seeding and result-table bookkeeping."""

import random
from pathlib import Path

import numpy as np
import pandas as pd


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def legacy_select_by(algorithm: str) -> str:
    """How the checkpoint of an old row (written before select_by existed) was chosen."""
    return "val_unmet" if algorithm.startswith(("dqn", "tabular_q")) else "none"


def read_results(path: Path) -> pd.DataFrame:
    """
    Read a results CSV. Tables written before these columns existed get:
        move_penalty  config.LEGACY_MOVE_PENALTY (the value they were run with)
        select_by     "val_unmet" for agents (the only rule then), "none" for baselines
    """
    from src import config

    table = pd.read_csv(path)
    if "move_penalty" not in table.columns:
        table["move_penalty"] = config.LEGACY_MOVE_PENALTY
    if "select_by" not in table.columns and "algorithm" in table.columns:
        table["select_by"] = table["algorithm"].map(legacy_select_by)
    return table


def penalty_tag(move_penalty: float) -> str:
    """Short text form of a penalty for file names, e.g. 0.05 -> 'pen0.05'."""
    return f"pen{move_penalty:g}"


def check_new_file(path: Path, overwrite: bool = False) -> None:
    """Refuse to replace an existing results/model file unless overwrite is set."""
    check_output_path(path)
    if Path(path).exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Use a new tag/penalty/seed, "
                              "or pass --overwrite if you really mean to replace it.")


# Columns compared when a new row has the same key as an existing one
_REPLAY_CHECK_COLS = ["unmet_rate", "unmet_pickups", "unmet_returns", "demand", "bikes_moved",
                      "val_unmet_rate"]


def append_results(new_rows: pd.DataFrame, path: Path, key_cols: list,
                   overwrite: bool = False) -> pd.DataFrame:
    """
    Add rows to a CSV results table without losing existing results.

    If a new row has the same key as an existing row:
      - identical results (e.g. re-running a deterministic baseline): the
        existing row is kept unchanged and the new one is dropped;
      - different results: FileExistsError, unless overwrite=True, in which
        case the old row is replaced.

    Inputs:
        new_rows  rows to add
        path      CSV file (created if missing)
        key_cols  columns that identify a unique experiment row
        overwrite allow replacing existing rows that differ
    Output:
        the full updated table (also written to disk)
    """
    path = Path(path)
    check_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_assumption_note()
    if new_rows.empty:
        return read_results(path) if path.exists() else new_rows
    new_rows = new_rows.assign(**assumption_columns())
    if path.exists():
        old = read_results(path)
        new_keys = new_rows[key_cols].drop_duplicates()
        merged = old.merge(new_keys, on=key_cols, how="left", indicator=True)
        clash = merged["_merge"].to_numpy() == "both"
        if clash.any() and not overwrite:
            pairs = old[clash].merge(new_rows, on=key_cols, suffixes=("_old", "_new"))
            cols = [c for c in _REPLAY_CHECK_COLS
                    if f"{c}_old" in pairs.columns and f"{c}_new" in pairs.columns]
            same = all(np.allclose(pairs[f"{c}_old"].astype(float), pairs[f"{c}_new"].astype(float),
                                   equal_nan=True) for c in cols)
            if not same or not cols:
                raise FileExistsError(
                    f"{int(clash.sum())} rows in {path} already have these keys and different "
                    f"results:\n{old[clash][key_cols].head().to_string(index=False)}\n"
                    "Use a new tag/penalty/seed, or pass --overwrite to replace them.")
            print(f"  {int(clash.sum())} rows already in {path.name} with identical results; kept")
            keep_new = new_rows.merge(old[clash][key_cols], on=key_cols, how="left", indicator=True)
            new_rows = new_rows[keep_new["_merge"].to_numpy() == "left_only"]
        elif clash.any():
            old = old[~clash]
        table = pd.concat([old, new_rows], ignore_index=True)
    else:
        table = new_rows.copy()
    table.to_csv(path, index=False)
    return table


PER_DAY_KEYS = ["algorithm", "n_stations", "features", "move_penalty", "select_by", "seed",
                "split", "day"]


def per_day_rows(keys: dict, split: str, metrics: dict, day_dates) -> list:
    """One row per replayed day from an evaluate_policy result, for paired comparisons."""
    rows = []
    for i, day in enumerate(metrics["days"]):
        rows.append({**keys, "split": split, "day": day, "date": str(day_dates[day]),
                     "unmet_rate": metrics["per_day_unmet_rate"][i],
                     "unmet": metrics["per_day_unmet"][i],
                     "demand": metrics["per_day_demand"][i],
                     "bikes_moved": metrics["per_day_bikes_moved"][i]})
    return rows


def metrics_to_row(metrics: dict) -> dict:
    """Pick the scalar metrics out of an evaluate_policy result."""
    keys = [
        "unmet_rate", "unmet_pickups", "unmet_returns", "demand",
        "bikes_moved", "noop_share", "total_reward", "mean_reward_per_day", "n_days",
    ]
    keys += [k for k in ("arrivals_blocked", "dropped_in_transit", "move_cost") if k in metrics]
    return {k: metrics[k] for k in keys}


ASSUMPTION_NOTE = (
    "Travel-time experiment (exploratory, separate from the frozen main study). "
    "Rebalancing speed is an ASSUMPTION: Citi Bike publishes no rebalancing data. "
    "Distances are straight lines between station coordinates. Move cost = penalty x bikes x "
    "(distance / median distance between the stations). Bikes that find a full destination "
    "wait and retry; bikes in transit at day end are dropped."
)


def assumption_columns() -> dict:
    """Columns stamped on every result row of a travel-time run (empty when travel is off)."""
    from src import config

    if config.TRAVEL_SPEED_KMH is None:
        return {}
    return {"assumed_travel_speed_kmh": config.TRAVEL_SPEED_KMH,
            "distance_cost": bool(config.DISTANCE_COST)}


def check_output_path(path: Path) -> None:
    """This copy may only write under results_traveltime/ (never the main study's results/)."""
    from src import config

    root = (config.PROJECT_ROOT / "results_traveltime").resolve()
    if root not in Path(path).resolve().parents:
        raise PermissionError(f"Refusing to write {path}: outside {root}")


def write_assumption_note() -> None:
    """ASSUMPTIONS.txt in the results folder, so the assumed speed travels with the outputs."""
    from src import config

    note = config.RESULTS_DIR / "ASSUMPTIONS.txt"
    check_output_path(note)
    if not note.exists():
        note.parent.mkdir(parents=True, exist_ok=True)
        speed = ("off (instant moves, as in the main study)" if config.TRAVEL_SPEED_KMH is None
                 else f"{config.TRAVEL_SPEED_KMH:g} km/h (ASSUMED)")
        note.write_text(f"Travel speed: {speed}\nDistance cost: {config.DISTANCE_COST}\n\n"
                        f"{ASSUMPTION_NOTE}\n", encoding="utf-8")
