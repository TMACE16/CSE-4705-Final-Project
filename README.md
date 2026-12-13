# Reinforcement Learning for Urban Bike-Share Rebalancing

Thomas Maceira · CSE 4705 · University of Connecticut · Fall 2026

A Gymnasium simulator built from real Citi Bike trips (July and August 2026), plus
baselines, tabular Q-learning and a Deep Q-Network (DQN) that decide when to move bikes
between stations. The goal is to reduce **unmet demand**: blocked pickups at empty
stations and blocked returns at full stations, as a share of all attempted pickups and
returns.

## Main finding

A ranked-action DQN reduces unmet demand compared with doing nothing, but it does **not**
beat a tuned threshold rule once both move about the same number of bikes. The early win
over a hand-set rule came from moving 2.5 times as many bikes.

Test-day results at 30 stations (10 held-out days):

| Policy | Unmet demand | Bikes moved |
| --- | --- | --- |
| No-move | 1.755% | 0 |
| Hand-set threshold rule (0.2 / 0.8) | 1.274% | 1,855 |
| Tuned threshold rule, best setting | 1.159% | 3,930 |
| Ranked DQN, move penalty 0.7 (5 seeds) | 1.542% | 792 |

Paired per-day gap at the chosen penalty (agent minus matched tuned rule): +0.080
percentage points, 95% bootstrap CI +0.007 to +0.153 (agent worse on 7 of 10 days).
The full write-up is in the final report.

## Repository layout

```
src/
  config.py            every setting, in one place
  env.py               Gymnasium simulator (one episode = one day, 96 x 15-minute steps)
  baselines.py         no-move, random, threshold-rule and move-every-step policies
  evaluate.py          one evaluation function used for every policy
  tabular_q.py         tabular Q-learning (small station counts only)
  dqn.py               Deep Q-Network (PyTorch)
  data_io.py           loads the saved arrays
  utils.py             seeding and results-table helpers
scripts/
  data_pipeline.py     raw CSVs -> cleaned trips -> station crosswalk -> arrays (.npz)
  run_baselines.py     evaluate the baselines
  train_tabular.py     train tabular Q-learning (5 stations)
  train_dqn.py         train the DQN (any station count, action mode and feature set)
  tune_threshold.py    grid-search the threshold rule on validation days
  analyze_tradeoff.py  unmet demand versus bikes moved, paired per-day comparison
  summarize_results.py mean and standard deviation tables and figures
tests/
  make_synthetic_data.py, smoke_test.py    end-to-end test on fake data
data/
  raw/                 NOT in this repository (see "Data" below)
  processed/           cleaned arrays used by every experiment (included)
results/               frozen results from December 7, 2026 (summary tables and figures)
docs/                  final report and notes
```

## Data

**Included.** `data/processed/` holds everything the experiments run on (a few MB):
per-station departure and arrival counts for each 15-minute step of each of the 62 days,
station capacities, cleaned hourly weather, the station crosswalk, the chronological
train / validation / test split (43 / 9 / 10 days), and `run_report.json` with cleaning
counts. You can reproduce every experiment from these files alone.

**Not included.** The raw trip files are about 10 million rows, too large for GitHub.
To rebuild `data/processed/` from scratch:

1. Download the Citi Bike trip files for July and August 2026 from the Citi Bike System
   Data page (https://citibikenyc.com/system-data). Use the New York files only, not the
   Jersey City (`JC-`) files. Put the 11 CSVs in `data/raw/`.
2. Run the data pipeline (see "Run order"). It downloads the GBFS station snapshot and
   the Meteostat weather for LaGuardia once and saves them in `data/raw/`.

Note: station IDs must be read as text. A numeric parser turns "6140.10" into "6140.1"
and breaks the station join, so the pipeline reads IDs as strings.

## Setup

1. Create a clean environment (do not use the Anaconda base environment):
   `conda create -n bikerl python=3.11`, then `conda activate bikerl`
2. `pip install -r requirements.txt`
3. Install PyTorch from pytorch.org (the CPU build is enough; everything here ran on CPU).

Run all commands from the project root.

## Check the code first (about 15 seconds)

    python tests/smoke_test.py

This runs the whole workflow on synthetic data in a temporary folder and must print
`SMOKE TEST PASSED`.

## Run order

    python -m scripts.data_pipeline                                   # build arrays for 5, 30, 50, 75 stations
    python -m scripts.run_baselines                                   # no-move, random, hand-set, move-every-step
    python -m scripts.tune_threshold                                  # tune the threshold rule on validation days
    python -m scripts.train_tabular                                   # tabular Q-learning, 5 stations
    python -m scripts.train_dqn --stations 30 --action-mode ranked    # ranked DQN (the recommended agent)
    python -m scripts.train_dqn --stations 30                         # all-pairs DQN, for comparison
    python -m scripts.analyze_tradeoff                                # trade-off curve and paired comparison
    python -m scripts.summarize_results                               # tables and figures in results/

Each script lists its options with `--help` (for example the move penalty, number of
seeds, episodes and feature set). DQN training defaults are long (3,000 episodes per
seed), so time a short run first, such as `--episodes 100 --seeds 0`.

### Action modes

`--action-mode pairs` lets the agent pick any (source, destination) station pair, which is
871 actions at 30 stations. `--action-mode ranked` lets it pick one of the 3 fullest
stations and one of the 3 emptiest, which is 10 actions including a no-op. The simulator
dynamics are identical in both modes.

## Method in brief

- **Simulator.** One episode is one day of 96 fifteen-minute steps. Stations start 50%
  full. Each step the policy acts, then that step's real departures and arrivals are
  applied. Blocked riders disappear. A move shifts 5 bikes and takes effect immediately.
- **Reward.** `-(blocked events + penalty x bikes moved) / 10`.
- **Fair comparison.** Every policy is compared at equal bikes moved. The move penalty is
  chosen on validation days by a rule fixed before test days were scored, and test days
  are used once.

## Exploratory travel-time experiment

An experiment with distance-based move delays was run in a separate copy of the code so
it could not change the frozen results. It is off by default. See `docs/` for details. In
that experiment the agent was still worse than the tuned rule at all three assumed speeds.

## Limitations

Only 10 test days; a small gap at 30 stations; one capacity snapshot, one weather
station, and the busiest stations only; instant, distance-free moves in the main study;
untuned DQN settings; and one summer of data. See the report for the full discussion.

## Data sources

- Citi Bike System Data (trip files, July and August 2026)
- Citi Bike GBFS `station_information` feed
- Meteostat hourly weather at LaGuardia Airport
