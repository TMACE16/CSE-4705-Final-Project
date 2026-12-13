"""
config.py

Single source of truth for every setting in the bike-share rebalancing project.
No logic that does work lives here. Every other module imports its values from
this file, so a value is defined once and cannot drift between modules.

Assumed layout: this file sits in <project_root>/src/config.py.
Set the environment variable BIKERL_ROOT to point the project at a different
data/results location (the smoke test uses this).
"""

import json
import os
from datetime import date, datetime
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("BIKERL_ROOT", Path(__file__).resolve().parent.parent))

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ----------------------------------------------------------------------------
# Travel-time experiment (exploratory, OFF by default)
# ----------------------------------------------------------------------------
# Switched on only by the environment variable BIKERL_TRAVEL_SPEED (km/h, or
# "inf" for instant moves through the travel-time code path), read once at
# import. Unset = off: the simulator behaves exactly as in the main study.
#   TRAVEL_SPEED_KMH  ASSUMED average rebalancing speed. Citi Bike publishes no
#                     rebalancing data; 10 / 15 / 25 km/h are assumptions.
#   DISTANCE_COST     scale each move's penalty by (distance / median distance
#                     between the condition's stations). On with travel time
#                     unless BIKERL_DISTANCE_COST=0.
_speed = os.environ.get("BIKERL_TRAVEL_SPEED", "").strip()
TRAVEL_SPEED_KMH = float(_speed) if _speed else None
DISTANCE_COST = TRAVEL_SPEED_KMH is not None and os.environ.get("BIKERL_DISTANCE_COST", "1") != "0"

# This copy never writes to the main study's results/ folder: outputs go to
# results_traveltime/<setting>/ (no_travel = travel time off).
if TRAVEL_SPEED_KMH is None:
    _setting = "no_travel"
else:
    _setting = f"speed{TRAVEL_SPEED_KMH:g}" + ("" if DISTANCE_COST else "_nodistcost")
RESULTS_DIR = PROJECT_ROOT / "results_traveltime" / _setting
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

# Citi Bike splits each month into numbered parts, e.g.
# 202607-citibike-tripdata_1.csv. One glob pattern per month, keyed by YYYYMM.
# The Jersey City files (JC-...) do not match these patterns.
TRIP_FILE_PATTERNS = {
    "202607": "202607-citibike-tripdata_*.csv",
    "202608": "202608-citibike-tripdata_*.csv",
}

# Safety checks: the pipeline stops if a part is missing or extra.
# Set EXPECTED_MONTH_ROWS to None to skip the row-total check.
EXPECTED_FILE_COUNTS = {"202607": 5, "202608": 6}
EXPECTED_MONTH_ROWS = {"202607": 4_993_137, "202608": 5_246_236}

# Raw snapshots saved once so results are reproducible
GBFS_URL = "https://gbfs.citibikenyc.com/gbfs/en/station_information.json"
GBFS_SNAPSHOT_PATH = RAW_DIR / "gbfs_station_information.json"
WEATHER_CACHE_PATH = RAW_DIR / "weather_hourly.parquet"

# Processed outputs
CLEAN_TRIPS_PATH = PROCESSED_DIR / "trips_clean.parquet"
STATION_TABLE_PATH = PROCESSED_DIR / "stations.parquet"
CROSSWALK_PATH = PROCESSED_DIR / "station_crosswalk.parquet"
WEATHER_CLEAN_PATH = PROCESSED_DIR / "weather_clean.parquet"
SPLIT_PATH = PROCESSED_DIR / "split.json"
RUN_REPORT_PATH = PROCESSED_DIR / "run_report.json"

# Result tables written by the experiment scripts
BASELINE_RESULTS_PATH = RESULTS_DIR / "baselines.csv"
RUN_RESULTS_PATH = RESULTS_DIR / "runs.csv"
CURVES_PATH = RESULTS_DIR / "learning_curves.csv"
PER_DAY_PATH = RESULTS_DIR / "per_day.csv"                     # one row per evaluated day
THRESHOLD_GRID_PATH = RESULTS_DIR / "threshold_grid.csv"       # tuning, validation days
THRESHOLD_TEST_PATH = RESULTS_DIR / "threshold_tuned_test.csv" # chosen settings, test days


def condition_path(n_stations: int) -> Path:
    """Path of the saved array file for one station-count condition."""
    return PROCESSED_DIR / f"arrays_{n_stations}_stations.npz"


# ----------------------------------------------------------------------------
# Study window
# ----------------------------------------------------------------------------
START_DATE = date(2026, 7, 1)
END_DATE = date(2026, 8, 31)
N_DAYS = (END_DATE - START_DATE).days + 1  # 62

# Trip timestamps are New York local time with no time zone attached.
LOCAL_TIMEZONE = "America/New_York"

# ----------------------------------------------------------------------------
# Trip cleaning
# ----------------------------------------------------------------------------
TRIP_COLUMNS = [
    "ride_id", "rideable_type", "started_at", "ended_at",
    "start_station_name", "start_station_id",
    "end_station_name", "end_station_id",
    "start_lat", "start_lng", "end_lat", "end_lng", "member_casual",
]

# Columns parsed as timestamps when the files are read
TRIP_DATE_COLUMNS = ["started_at", "ended_at"]

# Station identifiers must be read as text, never as numbers
# (a code like "6140.10" would otherwise become 6140.1).
TRIP_STRING_COLUMNS = [
    "ride_id", "start_station_id", "end_station_id",
    "start_station_name", "end_station_name",
]

# Columns that must not be null for a trip to be kept
REQUIRED_TRIP_COLUMNS = ["started_at", "ended_at", "start_station_id", "end_station_id"]

MIN_TRIP_SECONDS = 60            # trips shorter than 1 minute are removed
MAX_TRIP_SECONDS = 4 * 60 * 60   # trips longer than 4 hours are removed

# Guard against accidentally loading the Jersey City / Hoboken files
NON_NYC_FILE_PREFIXES = ("JC", "HB")

# ----------------------------------------------------------------------------
# Station table (GBFS)
# ----------------------------------------------------------------------------
# The GBFS feed mixes NYC with Jersey City and Hoboken. Those stations carry
# short names starting with these prefixes.
EXCLUDED_SHORT_NAME_PREFIXES = ("JC", "HB")

# Stations reporting zero docks are treated as invalid and excluded from selection
MIN_VALID_CAPACITY = 1

# Fallback matching (trip-file station -> GBFS station) by coordinates
MAX_COORDINATE_MATCH_METERS = 50

# ----------------------------------------------------------------------------
# Time grid
# ----------------------------------------------------------------------------
BIN_MINUTES = 15
BINS_PER_DAY = 24 * 60 // BIN_MINUTES  # 96

# ----------------------------------------------------------------------------
# Train / validation / test split (chronological, by day)
# ----------------------------------------------------------------------------
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# ----------------------------------------------------------------------------
# Station selection
# ----------------------------------------------------------------------------
# Conditions are nested: the 5-station set is the top 5 of the same ranking,
# the 30-station set the top 30, and so on.
# NOTE: tabular Q-learning cannot scale past a handful of stations (the table
# grows as 3^stations), so it runs on TABULAR_STATIONS only. DQN runs on all.
STATION_COUNTS = [5, 30, 50, 75]
TABULAR_STATIONS = 5

# Rank stations using training days only, so the test period cannot
# influence which stations are chosen.
RANK_ON_TRAIN_DAYS_ONLY = True

# ----------------------------------------------------------------------------
# Weather
# ----------------------------------------------------------------------------
WEATHER_STATION_ID = "72503"  # LaGuardia Airport (WMO ID)
WEATHER_COLUMNS = ["temp", "rhum", "prcp", "wdir", "wspd", "cldc", "coco"]
WEATHER_FILL_ZERO_COLUMNS = ["prcp"]

# Meteostat returns UTC timestamps in most versions. If you verify that your
# installed version already returns New York local time, set this to False.
WEATHER_INDEX_IS_UTC = True

# ----------------------------------------------------------------------------
# Simulator settings
# ----------------------------------------------------------------------------
INITIAL_INVENTORY_FRACTION = 0.5  # each station starts the day half full

# PLACEHOLDERS: tune these once you have looked at baseline results.
MOVE_SIZE = 5            # bikes moved per rebalancing action (one move per step)
MOVE_PENALTY = 0.05      # reward penalty per bike moved, in unmet-event units
REWARD_SCALE = 10.0      # rewards are divided by this to keep them small

# Every result row records the move penalty it was produced with (column
# "move_penalty"). Rows written before that column existed were all produced
# with this value; it is filled in when old tables are read. Do not change it.
LEGACY_MOVE_PENALTY = 0.05

# Feature groups in the agent's observation. Inventory is always included.
#   time     sin/cos of time of day + day-of-week one-hot
#   weather  scaled weather columns
#   flow     expected net flow (arrivals - departures) per station, divided by
#            capacity, over the next FLOW_HORIZON_BINS bins. Averaged over
#            TRAINING days only, separately for weekdays and weekends.
FEATURE_CONDITIONS = {
    "full": ["time", "weather", "flow"],
    "no_flow": ["time", "weather"],
    "no_weather": ["time", "flow"],
    "no_time": ["weather", "flow"],
    "inventory_only": [],
}
FLOW_HORIZON_BINS = 4   # 4 bins x 15 minutes = one hour ahead

# Action parameterization (the simulator's dynamics are identical in both):
#   "pairs"   action = (source station, destination station): n*(n-1)+1 actions
#   "ranked"  action = (i-th fullest station -> j-th emptiest station) for the
#             K fullest and K emptiest stations: only 1 + K*K actions
# "ranked" keeps the action space small no matter how many stations there are.
ACTION_MODE = "pairs"
RANKED_K = 3

# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
THRESHOLD_LOW = 0.20   # a station below this fraction of capacity is "low"
THRESHOLD_HIGH = 0.80  # a station above this fraction of capacity is "high"

# Grid searched by scripts/tune_threshold.py on validation days (move size fixed).
# The hand-set (THRESHOLD_LOW, THRESHOLD_HIGH) is inside this grid, so the
# tuned rule can never be worse than it on validation.
THRESHOLD_GRID_LOW = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
THRESHOLD_GRID_HIGH = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# ----------------------------------------------------------------------------
# Tabular Q-learning (inventory buckets + hour of day only)
# ----------------------------------------------------------------------------
TABULAR_EPISODES = 15000
TABULAR_ALPHA = 0.1
TABULAR_GAMMA = 0.97
TABULAR_EPS_START = 1.0
TABULAR_EPS_END = 0.05
TABULAR_EPS_DECAY_FRACTION = 0.7
TABULAR_EVAL_EVERY = 500
TABULAR_LEVEL_THRESHOLDS = [0.25, 0.75]   # -> 3 inventory levels per station
TABULAR_TIME_BLOCKS = 24                   # hour of day

# ----------------------------------------------------------------------------
# Deep Q-Network
# ----------------------------------------------------------------------------
DQN_EPISODES = 3000
DQN_HIDDEN = 256
DQN_LR = 1e-3
DQN_GAMMA = 0.97
DQN_BATCH = 64
DQN_BUFFER = 100_000
DQN_LEARNING_STARTS = 1_000
DQN_UPDATE_EVERY = 4
DQN_TARGET_UPDATE_STEPS = 500
DQN_EPS_START = 1.0
DQN_EPS_END = 0.05
DQN_EPS_DECAY_FRACTION = 0.6
DQN_EVAL_EVERY = 100
DQN_DOUBLE = True
# While exploring, take the no-op action with this probability instead of a random
# move. Random moves are mostly harmful, so this keeps early experience sensible.
# Set to 0.0 to explore uniformly over all actions.
DQN_NOOP_EXPLORE_PROB = 0.5
# Which checkpoint train_dqn keeps (always judged on VALIDATION days):
#   "val_reward"  highest mean reward per day, which includes the run's move penalty
#   "val_unmet"   lowest unmet rate, ignoring moves (used for runs before Dec 7)
DQN_SELECT_BY = "val_reward"

# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
SEEDS = [0, 1, 2, 3, 4]  # five seeds per condition


# ----------------------------------------------------------------------------
# Logging helpers
# ----------------------------------------------------------------------------
def settings_as_dict() -> dict:
    """Return every setting in this module as a JSON-friendly dictionary."""
    settings = {}
    for name, value in globals().items():
        if not name.isupper():
            continue
        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, (list, tuple)):
            value = [str(v) if isinstance(v, Path) else v for v in value]
        elif isinstance(value, date):
            value = value.isoformat()
        settings[name] = value
    return settings


def log_settings() -> dict:
    """Print all settings with a timestamp and return them for the run report."""
    settings = settings_as_dict()
    print(f"=== Settings used ({datetime.now().isoformat(timespec='seconds')}) ===")
    for name, value in settings.items():
        print(f"  {name}: {value}")
    return {"logged_at": datetime.now().isoformat(timespec="seconds"), **settings}


def use_travel_setting(speed_kmh, distance_cost: bool = True) -> None:
    """
    Switch the travel-time setting and every results path in-process, exactly
    as BIKERL_TRAVEL_SPEED / BIKERL_DISTANCE_COST do at import. Used by the
    smoke test; experiment runs use the environment variables.
    """
    global TRAVEL_SPEED_KMH, DISTANCE_COST, RESULTS_DIR, FIGURES_DIR, MODELS_DIR
    global BASELINE_RESULTS_PATH, RUN_RESULTS_PATH, CURVES_PATH, PER_DAY_PATH
    global THRESHOLD_GRID_PATH, THRESHOLD_TEST_PATH
    TRAVEL_SPEED_KMH = speed_kmh
    DISTANCE_COST = speed_kmh is not None and distance_cost
    name = ("no_travel" if speed_kmh is None
            else f"speed{speed_kmh:g}" + ("" if DISTANCE_COST else "_nodistcost"))
    RESULTS_DIR = PROJECT_ROOT / "results_traveltime" / name
    FIGURES_DIR = RESULTS_DIR / "figures"
    MODELS_DIR = RESULTS_DIR / "models"
    BASELINE_RESULTS_PATH = RESULTS_DIR / "baselines.csv"
    RUN_RESULTS_PATH = RESULTS_DIR / "runs.csv"
    CURVES_PATH = RESULTS_DIR / "learning_curves.csv"
    PER_DAY_PATH = RESULTS_DIR / "per_day.csv"
    THRESHOLD_GRID_PATH = RESULTS_DIR / "threshold_grid.csv"
    THRESHOLD_TEST_PATH = RESULTS_DIR / "threshold_tuned_test.csv"


def validate_settings() -> None:
    """Fail early if the settings contradict each other."""
    total = TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1.0, got {total}")
    if 24 * 60 % BIN_MINUTES != 0:
        raise ValueError("BIN_MINUTES must divide evenly into a day")
    if STATION_COUNTS != sorted(STATION_COUNTS):
        raise ValueError("STATION_COUNTS must be in ascending order")
    if TRAVEL_SPEED_KMH is not None and not TRAVEL_SPEED_KMH > 0:
        raise ValueError("BIKERL_TRAVEL_SPEED must be a positive number of km/h (or 'inf')")
    if RESULTS_DIR.parent.name != "results_traveltime":
        raise ValueError("This copy must write only under results_traveltime/")
    if DQN_SELECT_BY not in ("val_reward", "val_unmet"):
        raise ValueError("DQN_SELECT_BY must be 'val_reward' or 'val_unmet'")
    if not (THRESHOLD_LOW in THRESHOLD_GRID_LOW and THRESHOLD_HIGH in THRESHOLD_GRID_HIGH):
        raise ValueError("The hand-set threshold must be inside the tuning grid")
    if ACTION_MODE not in ("pairs", "ranked"):
        raise ValueError("ACTION_MODE must be 'pairs' or 'ranked'")
    if TABULAR_STATIONS not in STATION_COUNTS:
        raise ValueError("TABULAR_STATIONS must be one of STATION_COUNTS")
    if MIN_TRIP_SECONDS >= MAX_TRIP_SECONDS:
        raise ValueError("MIN_TRIP_SECONDS must be less than MAX_TRIP_SECONDS")
    for name, groups in FEATURE_CONDITIONS.items():
        if not set(groups) <= {"time", "weather", "flow"}:
            raise ValueError(f"Unknown feature group in FEATURE_CONDITIONS[{name!r}]")


if __name__ == "__main__":
    validate_settings()
    print(json.dumps(settings_as_dict(), indent=2))
