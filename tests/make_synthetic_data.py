"""
make_synthetic_data.py

Generates a small fake Citi Bike dataset in the same formats as the real files,
so the whole pipeline can be tested end to end without the real data:

    - July (5 parts) and August (6 parts) trip CSVs with the 13 real columns
    - a GBFS station_information JSON snapshot
    - an hourly weather cache (UTC, mostly-missing precipitation like the real data)

It deliberately includes the problems the pipeline must handle: null stations,
end-before-start rows, duplicate ride ids, too-short and too-long trips, trips
outside the study window, a trip crossing midnight at the end of August,
zero-capacity stations, Jersey City / Hoboken stations in GBFS, station codes
that differ between trip files and GBFS (trailing zeros, renamed codes), a
renamed station that only matches by coordinates, and stations that match
nothing.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SUFFIXES = ["05", "10", "13", "20"]


def _hour_profile():
    """Relative trip volume per hour of day with morning and evening peaks."""
    h = np.arange(24)
    p = 0.3 + np.exp(-0.5 * ((h - 8) / 1.5) ** 2) + 1.2 * np.exp(-0.5 * ((h - 17.5) / 2.0) ** 2)
    return p / p.sum()


def make_synthetic(raw_dir, gbfs_path, weather_path, n_stations=40, trips_per_day=700, seed=0):
    """
    Write the synthetic raw files. Returns a dict describing what was created.
    """
    rng = np.random.default_rng(seed)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ stations
    st = []
    for i in range(n_stations):
        st.append(
            {
                "i": i,
                "code": f"{5000 + i // 4}.{SUFFIXES[i % 4]}",
                "name": f"{10 + i} St & {1 + i % 9} Ave",
                "lat": 40.70 + rng.uniform(0, 0.10),
                "lon": -74.02 + rng.uniform(0, 0.08),
                "capacity": 0 if i % 13 == 7 else int(rng.integers(15, 60)),
            }
        )

    # GBFS entries (what the feed calls each station)
    gbfs = []
    for s in st:
        short, name = s["code"], s["name"]
        if short.endswith(".10") or short.endswith(".20"):
            short = short.rstrip("0")  # GBFS drops the trailing zero: "5000.10" -> "5000.1"
        if s["i"] % 7 == 3:
            short = f"ZZ{s['i']}"  # code differs -> must match by name
        if s["i"] % 7 == 5:
            short, name = f"YY{s['i']}", name + " (new)"  # code and name differ -> coordinates
        gbfs.append(
            {
                "station_id": f"{s['i']:08d}-aaaa-bbbb-cccc-{s['i']:012d}",
                "short_name": short,
                "name": name,
                "lat": s["lat"],
                "lon": s["lon"],
                "capacity": s["capacity"],
                "region_id": "71" if s["i"] % 5 else None,
            }
        )
    for k, code in enumerate(["JC001", "HB101", "JC002"]):  # not NYC
        gbfs.append(
            {
                "station_id": f"jc-{k}",
                "short_name": code,
                "name": f"Jersey Station {k}",
                "lat": 40.72,
                "lon": -74.05,
                "capacity": 20,
                "region_id": "70",
            }
        )
    Path(gbfs_path).parent.mkdir(parents=True, exist_ok=True)
    Path(gbfs_path).write_text(
        json.dumps({"last_updated": 1782000000, "ttl": 60, "version": "1.1",
                    "data": {"stations": gbfs}})
    )

    # Trip-file stations: the real ones plus two that exist nowhere in GBFS
    trip_st = [(s["code"], s["name"], s["lat"], s["lon"]) for s in st]
    trip_st += [("9999.01", "Ghost A", 41.00, -73.50), ("9999.02", "Ghost B", 41.01, -73.51)]
    n_trip_st = len(trip_st)

    # ------------------------------------------------------------------- trips
    pop = rng.lognormal(0.0, 1.0, n_trip_st)
    p_start = pop / pop.sum()
    p_end = pop[rng.permutation(n_trip_st)]
    p_end = p_end / p_end.sum()  # different popularity -> persistent imbalance
    profile = _hour_profile()

    days = pd.date_range("2026-06-30", "2026-09-01", freq="D")  # one extra day each side
    parts = []
    for day in days:
        n = int(rng.poisson(trips_per_day))
        hours = rng.choice(24, size=n, p=profile)
        secs = hours * 3600 + rng.integers(0, 3600, n)
        start = day + pd.to_timedelta(secs, unit="s") + pd.to_timedelta(rng.integers(0, 1000, n), unit="ms")
        dur = np.clip(rng.lognormal(6.4, 0.5, n), 75, 3 * 3600)  # median ~10 minutes
        parts.append(pd.DataFrame({"started_at": start, "dur": dur}))
    trips = pd.concat(parts, ignore_index=True)
    n = len(trips)
    trips["ended_at"] = trips["started_at"] + pd.to_timedelta(trips["dur"], unit="s")
    trips = trips.drop(columns="dur")
    for c in ("started_at", "ended_at"):  # millisecond precision, one consistent dtype
        trips[c] = trips[c].dt.floor("ms").astype("datetime64[us]")

    s_idx = rng.choice(n_trip_st, size=n, p=p_start)
    e_idx = rng.choice(n_trip_st, size=n, p=p_end)
    arr = np.array(trip_st, dtype=object)
    trips["start_station_name"] = arr[s_idx, 1]
    trips["start_station_id"] = arr[s_idx, 0]
    trips["end_station_name"] = arr[e_idx, 1]
    trips["end_station_id"] = arr[e_idx, 0]
    trips["start_lat"] = arr[s_idx, 2].astype(float)
    trips["start_lng"] = arr[s_idx, 3].astype(float)
    trips["end_lat"] = arr[e_idx, 2].astype(float)
    trips["end_lng"] = arr[e_idx, 3].astype(float)
    trips["rideable_type"] = rng.choice(["classic_bike", "electric_bike"], size=n)
    trips["member_casual"] = rng.choice(["member", "casual"], size=n, p=[0.72, 0.28])
    trips["ride_id"] = [f"R{k:08X}" for k in range(n)]

    # ---- inject the problems the pipeline must handle (all inside the window) ----
    inside = np.flatnonzero((trips["started_at"] >= "2026-07-03") & (trips["started_at"] < "2026-08-28"))
    pick = rng.permutation(inside)
    cursor = 0

    def take(k):
        nonlocal cursor
        out = pick[cursor:cursor + k]
        cursor += k
        return out

    null_rows = take(int(0.02 * n))
    trips.loc[null_rows, ["start_station_id", "start_station_name"]] = np.nan
    trips.loc[null_rows, "rideable_type"] = "electric_bike"

    swap = take(20)
    a, b = trips.loc[swap, "started_at"].copy(), trips.loc[swap, "ended_at"].copy()
    trips.loc[swap, "started_at"], trips.loc[swap, "ended_at"] = b.to_numpy(), a.to_numpy()

    short_rows = take(40)
    trips.loc[short_rows, "ended_at"] = trips.loc[short_rows, "started_at"] + pd.Timedelta(seconds=30)
    long_rows = take(15)
    trips.loc[long_rows, "ended_at"] = trips.loc[long_rows, "started_at"] + pd.Timedelta(hours=6)

    edge = take(4)  # exactly 60 s and exactly 4 h must be KEPT
    trips.loc[edge[:2], "ended_at"] = trips.loc[edge[:2], "started_at"] + pd.Timedelta(seconds=60)
    trips.loc[edge[2:], "ended_at"] = trips.loc[edge[2:], "started_at"] + pd.Timedelta(hours=4)

    mid = pd.DataFrame(trips.iloc[take(5)]).copy()  # trips crossing midnight on Aug 31 -> Sep 1
    mid["started_at"] = pd.Timestamp("2026-08-31 23:50:00")
    mid["ended_at"] = pd.Timestamp("2026-09-01 00:20:00")
    mid["ride_id"] = [f"MID{k}" for k in range(len(mid))]
    trips = pd.concat([trips, mid], ignore_index=True)

    dups = trips.iloc[take(30)]
    trips = pd.concat([trips, dups], ignore_index=True)

    # --------------------------------------------------------------- write CSVs
    cols = ["ride_id", "rideable_type", "started_at", "ended_at", "start_station_name",
            "start_station_id", "end_station_name", "end_station_id", "start_lat",
            "start_lng", "end_lat", "end_lng", "member_casual"]
    trips = trips[cols].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    for c in ("started_at", "ended_at"):
        trips[c] = trips[c].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]

    is_july_file = trips["started_at"] < "2026-08-01"
    written = {}
    for month, mask, n_parts in (("202607", is_july_file, 5), ("202608", ~is_july_file, 6)):
        sub = trips[mask].reset_index(drop=True)
        assign = rng.integers(0, n_parts, len(sub))
        for part in range(n_parts):
            sub[assign == part].to_csv(raw_dir / f"{month}-citibike-tripdata_{part + 1}.csv", index=False)
        written[month] = len(sub)

    # ----------------------------------------------------------------- weather
    idx = pd.date_range("2026-06-29 00:00", "2026-09-03 23:00", freq="h")  # naive UTC
    h = idx.hour.to_numpy()
    raining = rng.random(len(idx)) < 0.08
    w = pd.DataFrame(index=idx)
    w.index.name = "time"
    w["temp"] = np.round(25 + 5 * np.sin(2 * np.pi * (h - 14 + 4) / 24) + rng.normal(0, 1, len(idx)), 1)
    w["rhum"] = rng.integers(55, 95, len(idx))
    w["prcp"] = np.where(raining, np.round(rng.uniform(0.3, 6.0, len(idx)), 1), np.nan)
    w["snwd"] = np.nan
    w["wdir"] = rng.integers(0, 360, len(idx))
    w["wspd"] = np.round(rng.uniform(3, 25, len(idx)), 1)
    w["wpgt"] = np.nan
    w["pres"] = np.nan
    w["tsun"] = np.nan
    w["cldc"] = rng.integers(0, 9, len(idx))
    w["coco"] = np.where(raining, 7, rng.integers(1, 5, len(idx)))
    for c in w.columns:  # nullable dtypes with <NA>, like the real Meteostat output
        w[c] = w[c].astype("Float64")
    Path(weather_path).parent.mkdir(parents=True, exist_ok=True)
    w.to_parquet(weather_path)

    return {
        "rows_written": written,
        "n_trip_stations": n_trip_st,
        "gbfs_stations": len(gbfs),
        "zero_capacity_stations": sum(1 for s in st if s["capacity"] == 0),
    }
