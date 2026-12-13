# Reinforcement Learning for Bike-Share Rebalancing (Citi Bike, NYC)

A simulator built from real Citi Bike trips, plus baselines, tabular Q-learning and
a Deep Q-Network that learn to move bikes between stations to reduce unmet demand
(blocked pickups at empty stations and blocked returns at full stations).

## Layout

```
src/
  config.py          every setting, in one place
  env.py             Gymnasium simulator (one episode = one day, 96 x 15-minute steps)
  baselines.py       no-move, threshold-rule and random policies
  evaluate.py        one evaluation function used for every policy
  tabular_q.py       tabular Q-learning (small station counts only)
  dqn.py             Deep Q-Network (PyTorch)
  data_io.py         loads the saved arrays
  utils.py           seeding and results-table helpers
scripts/
  data_pipeline.py   raw CSVs -> cleaned trips -> station crosswalk -> arrays (.npz)
  run_baselines.py   evaluate the baselines
  train_tabular.py   train tabular Q-learning
  train_dqn.py       train DQN (any station count / feature condition)
  summarize_results.py   mean +/- std table and figures
tests/
  make_synthetic_data.py, smoke_test.py   end-to-end test on fake data
data/raw/            put the trip CSVs here (NYC files only, not JC-)
```

## Setup

1. Create a clean environment (do not use the Anaconda base environment):
   `conda create -n bikerl python=3.11`, `conda activate bikerl`
2. `pip install -r requirements.txt`
3. Install PyTorch from pytorch.org using the selector (CUDA build on the PC,
   CPU build on the laptop). Check on the PC: `python -c "import torch; print(torch.cuda.is_available())"`
4. Put the 11 trip files in `data/raw/` (`202607-citibike-tripdata_1.csv` ... `202608-citibike-tripdata_6.csv`).

All commands are run from the project root.

## Check the code first (about 15 seconds)

    python tests/smoke_test.py

Runs everything on synthetic data in a temporary folder. It must print
`SMOKE TEST PASSED`.

## Run order

    python -m scripts.data_pipeline              # build arrays for 5, 30, 50, 75 stations
    python -m scripts.run_baselines              # no-move / threshold / random
    python -m scripts.train_tabular              # 5 stations, 5 seeds
    python -m scripts.train_dqn --stations 30 --action-mode ranked   # recommended DQN
    python -m scripts.train_dqn --stations 30                        # all-pairs DQN, for comparison
    python -m scripts.summarize_results          # table + figures in results/

Training defaults are long (DQN 3000 episodes, tabular 15000). Time one short run
first, e.g. `--episodes 100 --seeds 0`, then multiply.

### Action modes

`--action-mode pairs` lets the agent pick any (source, destination) pair
(871 actions at 30 stations). `--action-mode ranked` lets it pick one of the K
fullest stations and one of the K emptiest (1 + K*K actions, K=3 by default).
The simulator's dynamics are identical; only the action parameterization differs.
Results are saved under the algorithm names `dqn` / `dqn_ranked` and
`tabular_q` / `tabular_q_ranked`.

Useful options:

    python -m scripts.data_pipeline --counts 5 30        # build fewer conditions
    python -m scripts.data_pipeline --refetch-gbfs       # new station snapshot
    python -m scripts.train_dqn --stations 30 --episodes 50 --seeds 0   # quick trial
    python -m scripts.train_dqn --stations 50 --action-mode ranked \
        --features full no_flow no_weather no_time inventory_only      # ablation

The first pipeline run downloads the GBFS snapshot and the weather once and saves
them in `data/raw/`; later runs reuse the saved copies.

## After the pipeline runs, read `data/processed/run_report.json`

It holds every number the report needs: rows removed by each cleaning rule,
the crosswalk match rate (stations and trip volume), how many trips fall fully
inside each station set, and the weather fill percentages. Check the crosswalk
match rate and the weather time conversion before trusting any results.

## Outputs

    data/processed/arrays_<n>_stations.npz     simulator input (one per station count)
    data/processed/run_report.json             counts and settings for the report
    results/baselines.csv, runs.csv            one row per policy / seed / split
    results/learning_curves.csv                validation curves
    results/summary_test.csv                   mean +/- std on the test days
    results/figures/*.png                      figures for slides
    results/models/                            saved Q-tables and network weights
