"""
data_pipeline.py

Builds everything the simulator needs from the raw Citi Bike files:

    raw trips -> clean -> station crosswalk -> station selection ->
    15-minute departure/arrival arrays + weather grid -> saved .npz per condition

Run from the project root:
    python -m scripts.data_pipeline
    python -m scripts.data_pipeline --counts 5 30 --refetch-gbfs

Stage functions are at the top of the file; main() at the bottom only calls
them in order.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}


# ============================================================================
# 1. Trips: find, load, guard, clean
# ============================================================================
def find_trip_files(raw_dir, patterns, expected_counts):
    """
    Find every numbered part file for each month.

    Inputs:
        raw_dir          folder holding the raw CSVs
        patterns         {"202607": "202607-citibike-tripdata_*.csv", ...}
        expected_counts  {"202607": 5, "202608": 6}
    Output:
        list of Paths ordered by month and then by part number
    Raises ValueError if any month has the wrong number of files.
    """
    files = []
    for month, pattern in patterns.items():
        found = sorted(
            Path(raw_dir).glob(pattern),
            key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
        )
        if len(found) != expected_counts[month]:
            raise ValueError(
                f"{month}: expected {expected_counts[month]} files, "
                f"found {len(found)} in {raw_dir}"
            )
        files.extend(found)
    return files


def load_raw_trips(files, columns, string_columns, date_columns, expected_month_rows=None):
    """
    Read every part file and stack them into one table.

    Output: (trips, raw_row_count). trips has an extra "source_file" column.
    Raises ValueError if a month's total row count does not match expectations.
    """
    parts = []
    for path in files:
        # Default C engine on purpose: engine="pyarrow" infers numbers before
        # applying dtype and turns station codes like "6140.10" into "6140.1".
        part = pd.read_csv(
            path,
            usecols=columns,
            dtype={col: "string" for col in string_columns},
            parse_dates=date_columns,
        )
        part["source_file"] = path.name
        print(f"  {path.name}: {len(part):,} rows")
        parts.append(part)

    trips = pd.concat(parts, ignore_index=True)
    del parts

    trips = trips.astype(
        {"rideable_type": "category", "member_casual": "category", "source_file": "category"}
    )

    if expected_month_rows is not None:
        month_of_row = trips["source_file"].astype("string").str[:6]
        for month, expected in expected_month_rows.items():
            actual = int((month_of_row == month).sum())
            if actual != expected:
                raise ValueError(f"{month}: expected {expected:,} rows, loaded {actual:,}")

    return trips, len(trips)


def assert_nyc_only(trips, files):
    """Stop the run if Jersey City / Hoboken data was loaded by mistake."""
    prefixes = tuple(p.upper() for p in config.NON_NYC_FILE_PREFIXES)
    bad = [f.name for f in files if f.name.upper().startswith(prefixes)]
    if bad:
        raise ValueError(f"Non-NYC trip files loaded: {bad}")

    codes = trips["start_station_id"].dropna()
    codes = codes.sample(min(len(codes), 200_000), random_state=0).str.upper()
    share = np.zeros(len(codes), dtype=bool)
    for p in prefixes:
        share |= codes.str.startswith(p).to_numpy()
    if share.mean() > 0.01:
        raise ValueError(
            f"{share.mean():.1%} of sampled station codes start with {prefixes}; "
            f"these look like Jersey City / Hoboken trips."
        )


def clean_trips(trips, min_seconds, max_seconds):
    """
    Clean the raw trip table and report how many rows each rule removed.

    Rules are applied in a fixed order, and each rule's count only includes
    rows that survived the earlier rules, so the counts add up exactly.

    Order of rules:
        1. Drop rows with nulls in config.REQUIRED_TRIP_COLUMNS
        2. Drop trips where ended_at is before started_at
        3. Drop duplicate ride_id values (keep the first occurrence)
        4. Drop trips strictly shorter than min_seconds or strictly longer than
           max_seconds (trips of exactly the limits are kept)
        5. Drop trips that START outside config.START_DATE .. config.END_DATE

    Returns (clean, stats). clean has a reset index and a "duration_s" column.
    stats holds plain ints/floats only (JSON-safe); percentages are relative to
    rows_in. Raises AssertionError if the removed counts do not reconcile.
    """
    rows_in = len(trips)

    # Rule 1: nulls (tally by bike type BEFORE dropping)
    null_mask = trips[config.REQUIRED_TRIP_COLUMNS].isna().any(axis=1)
    removed_nulls = int(null_mask.sum())
    null_counts = trips.loc[null_mask, "rideable_type"].value_counts()
    nulls_by_rideable_type = {str(k): int(v) for k, v in null_counts.items() if v > 0}
    trips = trips[~null_mask]

    # Rule 2: end before start (equal times are handled by the duration rule)
    order_ok = trips["ended_at"] >= trips["started_at"]
    removed_end_before_start = int((~order_ok).sum())
    trips = trips[order_ok]

    # Rule 3: duplicate ride ids
    is_duplicate = trips["ride_id"].duplicated(keep="first")
    removed_duplicates = int(is_duplicate.sum())
    trips = trips[~is_duplicate]

    # Rule 4: duration window
    trips = trips.assign(
        duration_s=(trips["ended_at"] - trips["started_at"]).dt.total_seconds()
    )
    in_duration_window = (trips["duration_s"] >= min_seconds) & (trips["duration_s"] <= max_seconds)
    removed_duration = int((~in_duration_window).sum())
    trips = trips[in_duration_window]

    # Rule 5: trip must start inside the study window (END_DATE is inclusive)
    window_start = pd.Timestamp(config.START_DATE)
    window_end = pd.Timestamp(config.END_DATE) + pd.Timedelta(days=1)
    in_study_window = (trips["started_at"] >= window_start) & (trips["started_at"] < window_end)
    removed_outside_window = int((~in_study_window).sum())
    trips = trips[in_study_window]

    clean = trips.reset_index(drop=True)
    rows_out = len(clean)

    removed_total = (
        removed_nulls + removed_end_before_start + removed_duplicates
        + removed_duration + removed_outside_window
    )
    assert rows_in - removed_total == rows_out, (
        f"Row counts do not reconcile: {rows_in} in, {removed_total} removed, {rows_out} out"
    )

    stats = {
        "rows_in": rows_in,
        "rows_out": rows_out,
        "removed_nulls": removed_nulls,
        "removed_end_before_start": removed_end_before_start,
        "removed_duplicates": removed_duplicates,
        "removed_duration": removed_duration,
        "removed_outside_window": removed_outside_window,
        "pct_nulls": removed_nulls / rows_in * 100,
        "pct_end_before_start": removed_end_before_start / rows_in * 100,
        "pct_duplicates": removed_duplicates / rows_in * 100,
        "pct_duration": removed_duration / rows_in * 100,
        "pct_outside_window": removed_outside_window / rows_in * 100,
        "pct_total": removed_total / rows_in * 100,
        "nulls_by_rideable_type": nulls_by_rideable_type,
    }
    return clean, stats


# ============================================================================
# 2. Stations: GBFS snapshot, NYC filter, capacity check, crosswalk
# ============================================================================
def fetch_gbfs_snapshot(url, out_path):
    """Download the GBFS station_information feed once and save the raw JSON."""
    import requests

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(response.text, encoding="utf-8")
    print(f"  Saved GBFS snapshot to {out_path}")


def load_gbfs_snapshot(path):
    """
    Load the saved GBFS JSON into a table with columns
    station_id, short_name, name, capacity, lat, lon, region_id.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    df = pd.DataFrame(payload["data"]["stations"])
    wanted = ["station_id", "short_name", "name", "capacity", "lat", "lon", "region_id"]
    for col in wanted:
        if col not in df.columns:
            df[col] = None
    df = df[wanted].copy()
    df["station_id"] = df["station_id"].astype(str)
    df["short_name"] = df["short_name"].astype("string")
    df["name"] = df["name"].astype("string")
    df["capacity"] = pd.to_numeric(df["capacity"], errors="coerce").fillna(0).astype(int)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df


def filter_nyc_stations(stations):
    """
    Remove Jersey City and Hoboken stations (short names starting with the
    prefixes in config). Some NYC stations have no region_id, so the prefix is
    more reliable than the region.

    Returns (stations, stats).
    """
    short = stations["short_name"].fillna("").astype(str).str.upper()
    is_non_nyc = np.zeros(len(stations), dtype=bool)
    for prefix in config.EXCLUDED_SHORT_NAME_PREFIXES:
        is_non_nyc |= short.str.startswith(prefix.upper()).to_numpy()
    nyc = stations[~is_non_nyc].reset_index(drop=True)
    stats = {
        "stations_total": int(len(stations)),
        "removed_non_nyc": int(is_non_nyc.sum()),
        "stations_nyc": int(len(nyc)),
    }
    return nyc, stats


def flag_invalid_capacity(stations, min_capacity):
    """Add a valid_capacity flag (capacity >= min_capacity) and count the invalid ones."""
    out = stations.copy()
    out["valid_capacity"] = out["capacity"] >= min_capacity
    stats = {
        "zero_or_invalid_capacity": int((~out["valid_capacity"]).sum()),
        "valid_capacity": int(out["valid_capacity"].sum()),
    }
    return out, stats


_NUMERIC_CODE = re.compile(r"^\d+(\.\d+)?$")


def normalize_station_code(code):
    """
    Canonical form of a station code so trip files and GBFS can be compared.
    Numeric codes lose leading and trailing zeros ("6140.10" -> "6140.1");
    other codes are just stripped and upper-cased ("hb303" -> "HB303").
    """
    if code is None or pd.isna(code):
        return None
    s = str(code).strip().upper()
    if _NUMERIC_CODE.match(s):
        if "." in s:
            whole, frac = s.split(".")
            frac = frac.rstrip("0")
            return f"{int(whole)}.{frac}" if frac else str(int(whole))
        return str(int(s))
    return s


def normalize_station_name(name):
    """Lower-case, '&' -> 'and', punctuation removed, whitespace collapsed."""
    if name is None or pd.isna(name):
        return None
    s = str(name).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip() or None


def _summarize_trip_stations(trips):
    """One row per station code seen in the trip data, with name, location and volume."""
    s = trips.groupby("start_station_id").agg(
        name=("start_station_name", "first"),
        lat=("start_lat", "mean"),
        lng=("start_lng", "mean"),
        n=("ride_id", "size"),
    )
    e = trips.groupby("end_station_id").agg(
        name=("end_station_name", "first"),
        lat=("end_lat", "mean"),
        lng=("end_lng", "mean"),
        n=("ride_id", "size"),
    )
    both = s.join(e, how="outer", lsuffix="_s", rsuffix="_e")
    out = pd.DataFrame(index=both.index)
    out["name"] = both["name_s"].fillna(both["name_e"])
    out["lat"] = both["lat_s"].fillna(both["lat_e"])
    out["lng"] = both["lng_s"].fillna(both["lng_e"])
    out["n_events"] = both["n_s"].fillna(0) + both["n_e"].fillna(0)
    out.index.name = "trip_code"
    return out.reset_index()


def _unique_lookup(values):
    """Map value -> row position for values that appear exactly once; count the ambiguous ones."""
    counts = values.value_counts(dropna=True)
    unique_values = set(counts[counts == 1].index)
    lookup = {v: i for i, v in values.items() if v in unique_values}
    return lookup, int((counts > 1).sum())


def build_crosswalk(trips, stations, max_meters):
    """
    Match every station code in the trip files to a GBFS station.

    Matching order: (1) normalized station code vs GBFS short_name,
    (2) normalized station name, (3) nearest GBFS station by coordinates within
    max_meters. GBFS codes or names that are not unique after normalization are
    never used for matching.

    Output: (crosswalk, stats). crosswalk has one row per trip-file station:
        trip_code, name, lat, lng, n_events, station_id (GBFS id or None),
        match_method, capacity, valid_capacity
    """
    trip_st = _summarize_trip_stations(trips)
    trip_st["code_norm"] = trip_st["trip_code"].map(normalize_station_code)
    trip_st["name_norm"] = trip_st["name"].map(normalize_station_name)

    g = stations.reset_index(drop=True).copy()
    g["code_norm"] = g["short_name"].map(normalize_station_code)
    g["name_norm"] = g["name"].map(normalize_station_name)
    code_map, ambiguous_codes = _unique_lookup(g["code_norm"])
    name_map, ambiguous_names = _unique_lookup(g["name_norm"])

    match_idx = pd.Series(-1, index=trip_st.index, dtype="int64")
    method = pd.Series(None, index=trip_st.index, dtype="object")

    # (1) by code
    by_code = trip_st["code_norm"].map(code_map)
    hit = by_code.notna()
    match_idx[hit] = by_code[hit].astype(int)
    method[hit] = "code"

    # (2) by name
    todo = match_idx < 0
    by_name = trip_st.loc[todo, "name_norm"].map(name_map)
    hit = by_name.notna()
    hit_index = by_name.index[hit]
    match_idx[hit_index] = by_name[hit].astype(int)
    method[hit_index] = "name"

    # (3) by coordinates
    todo = (match_idx < 0) & trip_st["lat"].notna() & trip_st["lng"].notna()
    if todo.any():
        glat = g["lat"].to_numpy(dtype=float)
        glon = g["lon"].to_numpy(dtype=float)
        cos_lat = np.cos(np.radians(40.7))
        for i in trip_st.index[todo]:
            dy = (glat - trip_st.at[i, "lat"]) * 110_540.0
            dx = (glon - trip_st.at[i, "lng"]) * 111_320.0 * cos_lat
            dist = np.hypot(dx, dy)
            if np.isnan(dist).all():
                continue
            j = int(np.nanargmin(dist))
            if dist[j] <= max_meters:
                match_idx[i] = j
                method[i] = "coords"

    matched = (match_idx >= 0).to_numpy()
    cw = trip_st[["trip_code", "name", "lat", "lng", "n_events"]].copy()
    cw["trip_code"] = cw["trip_code"].astype(str)
    cw["name"] = cw["name"].astype(object)
    cw["station_id"] = pd.Series([None] * len(cw), dtype="object")
    cw["capacity"] = 0
    cw["valid_capacity"] = False
    cw["match_method"] = method
    rows = match_idx[matched].to_numpy()
    cw.loc[matched, "station_id"] = g.loc[rows, "station_id"].to_numpy()
    cw.loc[matched, "capacity"] = g.loc[rows, "capacity"].to_numpy()
    cw.loc[matched, "valid_capacity"] = g.loc[rows, "valid_capacity"].to_numpy()
    cw = cw.reset_index(drop=True)

    total_events = float(cw["n_events"].sum())
    unmatched = cw[~matched].sort_values("n_events", ascending=False)
    stats = {
        "trip_file_stations": int(len(cw)),
        "matched_by_code": int((cw["match_method"] == "code").sum()),
        "matched_by_name": int((cw["match_method"] == "name").sum()),
        "matched_by_coords": int((cw["match_method"] == "coords").sum()),
        "unmatched": int((~matched).sum()),
        "match_rate_stations_pct": float(matched.mean() * 100),
        "match_rate_volume_pct": float(cw.loc[matched, "n_events"].sum() / total_events * 100)
        if total_events else 0.0,
        "usable_stations": int((matched & cw["valid_capacity"].to_numpy()).sum()),
        "ambiguous_gbfs_codes": ambiguous_codes,
        "ambiguous_gbfs_names": ambiguous_names,
        "unmatched_examples": [str(n) for n in unmatched["name"].head(10)],
    }
    return cw, stats


# ============================================================================
# 3. Calendar and split
# ============================================================================
def make_day_index(start, end):
    """Every calendar day from start to end inclusive, as a list of dates."""
    return [d.date() for d in pd.date_range(start, end, freq="D")]


def split_days(days, train_frac, val_frac, test_frac):
    """
    Chronological split by day. Returns {date: "train" | "val" | "test"}.
    Train takes the first days, then validation, then test (the test set is
    the final days of the window).
    """
    n = len(days)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) < 1 or abs(n_test - round(n * test_frac)) > 1:
        raise ValueError(f"Cannot split {n} days into {train_frac}/{val_frac}/{test_frac}")
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    return dict(zip(days, labels))


# ============================================================================
# 4. Event indices, station activity and selection
# ============================================================================
def _positions(series, code_to_pos):
    """Position of each row's station code in code_to_pos, or -1 if unknown."""
    cat = series.astype("category")
    lookup = np.array([code_to_pos.get(str(c), -1) for c in cat.cat.categories], dtype=np.int32)
    codes = cat.cat.codes.to_numpy()
    return np.where(codes >= 0, lookup[np.clip(codes, 0, None)], -1).astype(np.int32)


def compute_event_indices(trips, crosswalk, days):
    """
    Convert every trip into integer indices once, so later steps are fast.

    Output: dict with
        all_ids      sorted list of usable GBFS station ids (matched, valid capacity)
        start_pos, end_pos     index into all_ids, or -1 if the station is not usable
        start_day, end_day     index into days, or -1 if outside the window
        start_bin, end_bin     15-minute bin of the day
    """
    usable = crosswalk[crosswalk["station_id"].notna() & crosswalk["valid_capacity"]]
    all_ids = sorted(usable["station_id"].unique())
    gid_to_pos = {gid: i for i, gid in enumerate(all_ids)}
    code_to_pos = {str(r.trip_code): gid_to_pos[r.station_id] for r in usable.itertuples()}

    ev = {"all_ids": all_ids}
    ev["start_pos"] = _positions(trips["start_station_id"], code_to_pos)
    ev["end_pos"] = _positions(trips["end_station_id"], code_to_pos)

    day0 = pd.Timestamp(days[0])
    n_days = len(days)
    for side, col in (("start", "started_at"), ("end", "ended_at")):
        ts = trips[col]
        day = (ts.dt.normalize() - day0).dt.days.to_numpy()
        ev[f"{side}_day"] = np.where((day >= 0) & (day < n_days), day, -1).astype(np.int32)
        minutes = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
        ev[f"{side}_bin"] = (minutes // config.BIN_MINUTES).astype(np.int32)
    return ev


def compute_station_activity(ev, rank_day_mask):
    """
    Departures plus arrivals per usable station, counting only the days where
    rank_day_mask is True. Output: Series indexed by GBFS station id.
    """
    n_all = len(ev["all_ids"])
    total = np.zeros(n_all, dtype=np.int64)
    for side in ("start", "end"):
        pos, day = ev[f"{side}_pos"], ev[f"{side}_day"]
        ok = (pos >= 0) & (day >= 0)
        ok[ok] = rank_day_mask[day[ok]]
        total += np.bincount(pos[ok], minlength=n_all)
    return pd.Series(total, index=ev["all_ids"], name="activity")


def select_stations(activity, n_stations):
    """The n busiest stations, busiest first (ties broken by station id)."""
    if n_stations > len(activity):
        raise ValueError(
            f"Asked for {n_stations} stations but only {len(activity)} are usable "
            f"(matched to GBFS with valid capacity)."
        )
    ranked = activity.sort_index().sort_values(ascending=False, kind="stable")
    return list(ranked.index[:n_stations])


# ============================================================================
# 5. Weather
# ============================================================================
def fetch_weather(station_id, start, end, out_path):
    """
    Download hourly weather once and cache it. The range is padded by a day or
    two on each side so the local-time conversion has no gaps at the edges.
    """
    import meteostat as ms
    from datetime import datetime, timedelta

    fetch_start = datetime.combine(start, datetime.min.time()) - timedelta(days=1)
    fetch_end = datetime.combine(end, datetime.min.time()) + timedelta(days=2)
    df = ms.hourly(station_id, fetch_start, fetch_end).fetch()
    if df is None or df.empty:
        raise RuntimeError(f"Meteostat returned no data for station {station_id}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print(f"  Saved {len(df)} weather rows to {out_path}")


def clean_weather(cache_path, keep_cols, zero_fill_cols, tz, index_is_utc, start, end):
    """
    Load the cached weather, convert to New York local time, reindex to every
    hour of the study window, and fill gaps.

    Precipitation gaps become zero (METAR-style data often omits dry hours).
    Other columns are interpolated across short gaps (categorical coco is
    carried forward). Raises if anything is still missing afterward.

    Output: (hourly DataFrame with one row per local hour, stats)
    """
    raw = pd.read_parquet(cache_path)
    if "time" in raw.columns:
        raw = raw.set_index("time")
    idx = pd.DatetimeIndex(raw.index)
    if idx.tz is None and index_is_utc:
        idx = idx.tz_localize("UTC")
    if idx.tz is not None:
        idx = idx.tz_convert(tz).tz_localize(None)
    raw.index = idx
    raw = raw[~raw.index.duplicated(keep="first")].sort_index()

    missing_cols = [c for c in keep_cols if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Weather columns missing from cache: {missing_cols}")

    full_index = pd.date_range(
        pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h"
    )
    w = pd.DataFrame(
        {
            c: pd.to_numeric(raw[c], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
            for c in keep_cols
        },
        index=raw.index,
    ).reindex(full_index)

    missing_before = {c: float(w[c].isna().mean() * 100) for c in keep_cols}
    other_nan_before = int(w[[c for c in keep_cols if c not in zero_fill_cols]].isna().sum().sum())

    for c in keep_cols:
        if c in zero_fill_cols:
            w[c] = w[c].fillna(0.0)
        elif c == "coco":
            w[c] = w[c].ffill().bfill()
        else:
            w[c] = w[c].interpolate(limit=6, limit_direction="both").ffill().bfill()

    if w.isna().any().any():
        raise ValueError("Weather still has missing values after filling")

    stats = {
        "hours": int(len(w)),
        "missing_pct_before_fill": {k: round(v, 2) for k, v in missing_before.items()},
        "non_precip_cells_filled": other_nan_before,
    }
    return w, stats


def weather_to_grid(weather, days):
    """
    Expand hourly weather to 15-minute bins.

    Output: (grid float32 [days, bins, features], feature_names)
    """
    n_days = len(days)
    expected = n_days * 24
    if len(weather) != expected or weather.index[0] != pd.Timestamp(days[0]):
        raise ValueError(
            f"Weather has {len(weather)} hours starting {weather.index[0]}; "
            f"expected {expected} hours starting {pd.Timestamp(days[0])}"
        )
    hourly = weather.to_numpy(dtype=np.float32).reshape(n_days, 24, weather.shape[1])
    grid = np.repeat(hourly, 60 // config.BIN_MINUTES, axis=1)
    return grid, list(weather.columns)


# ============================================================================
# 6. Arrays for one station-count condition
# ============================================================================
def build_event_arrays(ev, station_ids, n_days):
    """
    Count departures and arrivals per day, 15-minute bin and station.

    A trip is a departure at its start station (at its start time) and an
    arrival at its end station (at its end time). Each end is counted only if
    that station is in the chosen set, so trips crossing the edge of the set
    count once. Arrivals after the last day are dropped (and counted).

    Output: (departures int32 [D, B, S], arrivals int32 [D, B, S], stats)
    """
    B = config.BINS_PER_DAY
    S = len(station_ids)
    gid_to_pos = {gid: i for i, gid in enumerate(ev["all_ids"])}

    # Extra last slot stays -1 so that position -1 (unusable station) maps to -1
    g2l = np.full(len(ev["all_ids"]) + 1, -1, dtype=np.int32)
    for local, gid in enumerate(station_ids):
        g2l[gid_to_pos[gid]] = local

    start_local = g2l[ev["start_pos"]]
    end_local = g2l[ev["end_pos"]]

    def count(local, day, bin_):
        ok = (local >= 0) & (day >= 0)
        flat = (day[ok].astype(np.int64) * B + bin_[ok]) * S + local[ok]
        return np.bincount(flat, minlength=n_days * B * S).reshape(n_days, B, S).astype(np.int32)

    dep = count(start_local, ev["start_day"], ev["start_bin"])
    arr = count(end_local, ev["end_day"], ev["end_bin"])

    s_in = start_local >= 0
    e_in = end_local >= 0
    n_trips = len(start_local)
    stats = {
        "stations": S,
        "departures_in_subset": int(dep.sum()),
        "arrivals_in_subset": int(arr.sum()),
        "trips_both_ends_in_subset": int((s_in & e_in).sum()),
        "trips_only_start_in_subset": int((s_in & ~e_in).sum()),
        "trips_only_end_in_subset": int((~s_in & e_in).sum()),
        "trips_neither_end_in_subset": int((~s_in & ~e_in).sum()),
        "arrivals_dropped_after_window": int((e_in & (ev["end_day"] < 0)).sum()),
        "share_trips_touching_subset_pct": float((s_in | e_in).sum() / n_trips * 100),
        "share_trips_fully_inside_pct": float((s_in & e_in).sum() / n_trips * 100),
    }
    return dep, arr, stats


def build_condition(n_stations, ev, stations, station_ids, days, split_code,
                    weather_grid, weather_names):
    """
    Assemble everything one station-count condition needs.

    Output: (condition dict of arrays ready for np.savez, stats)
    """
    dep, arr, stats = build_event_arrays(ev, station_ids, len(days))
    info = stations.set_index("station_id").loc[list(station_ids)]
    condition = {
        "departures": dep,
        "arrivals": arr,
        "capacity": info["capacity"].to_numpy(dtype=np.int32),
        "weather": weather_grid.astype(np.float32),
        "weather_names": np.array(weather_names, dtype=str),
        "split_code": split_code.astype(np.int8),
        "station_ids": np.array(station_ids, dtype=str),
        "station_names": info["name"].astype(str).to_numpy(dtype=str),
        "day_dates": np.array([d.isoformat() for d in days], dtype=str),
        "lat": info["lat"].to_numpy(dtype=np.float64),
        "lon": info["lon"].to_numpy(dtype=np.float64),
    }
    stats["n_stations_requested"] = int(n_stations)
    stats["total_capacity"] = int(condition["capacity"].sum())
    stats["mean_daily_events"] = float((dep.sum() + arr.sum()) / len(days))
    return condition, stats


def validate_outputs(condition, stats, trips, crosswalk, days, n_sample_days=3):
    """
    Sanity-check one condition. Raises ValueError on the first failure.

    Checks: shapes, no negatives, positive capacities, finite weather, valid
    split codes, totals match the counts from the event indices, and a few
    sample days recomputed independently with pandas.
    """
    dep, arr = condition["departures"], condition["arrivals"]
    D, B, S = dep.shape

    def fail(msg):
        raise ValueError(f"Validation failed: {msg}")

    if D != len(days) or B != config.BINS_PER_DAY:
        fail(f"array shape {dep.shape} does not match {len(days)} days x {config.BINS_PER_DAY} bins")
    if arr.shape != dep.shape:
        fail("departures and arrivals have different shapes")
    if (dep < 0).any() or (arr < 0).any():
        fail("negative counts")
    if len(condition["station_ids"]) != S or condition["capacity"].shape != (S,):
        fail("station count does not match array shapes")
    if (condition["capacity"] < config.MIN_VALID_CAPACITY).any():
        fail("a selected station has invalid capacity")
    if not np.isfinite(condition["weather"]).all():
        fail("weather contains NaN or infinite values")
    if condition["weather"].shape[:2] != (D, B):
        fail("weather grid shape does not match days x bins")
    if not set(np.unique(condition["split_code"])) <= set(SPLIT_CODES.values()):
        fail("split codes outside train/val/test")
    if int(dep.sum()) != stats["departures_in_subset"] or int(arr.sum()) != stats["arrivals_in_subset"]:
        fail("array totals do not match the counted events")

    # Independent recomputation for a few days
    station_ids = [str(s) for s in condition["station_ids"]]
    local_of = {gid: i for i, gid in enumerate(station_ids)}
    code_to_local = {
        str(r.trip_code): local_of[r.station_id]
        for r in crosswalk[crosswalk["station_id"].isin(station_ids)].itertuples()
    }
    for d in sorted({0, D // 2, D - 1})[:n_sample_days]:
        lo = pd.Timestamp(days[d])
        hi = lo + pd.Timedelta(days=1)
        for side, col, arrays in (("start_station_id", "started_at", dep), ("end_station_id", "ended_at", arr)):
            sub = trips.loc[(trips[col] >= lo) & (trips[col] < hi), [side, col]]
            pos = sub[side].astype(str).map(code_to_local)
            ok = pos.notna().to_numpy()
            ts = sub.loc[ok, col]
            bins = ((ts.dt.hour * 60 + ts.dt.minute) // config.BIN_MINUTES).to_numpy()
            expected = np.zeros((B, S), dtype=np.int64)
            np.add.at(expected, (bins, pos[ok].astype(int).to_numpy()), 1)
            if not np.array_equal(expected, arrays[d]):
                fail(f"day {days[d]} {col} counts differ from an independent recount")


def save_condition(condition, path):
    """Write one condition to a compressed .npz file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **condition)
    print(f"  Saved {path}")


def save_tables(crosswalk, stations, weather, split, trips=None):
    """Write the shared tables and the split definition to data/processed."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    crosswalk.to_parquet(config.CROSSWALK_PATH)
    stations.to_parquet(config.STATION_TABLE_PATH)
    weather.to_parquet(config.WEATHER_CLEAN_PATH)
    config.SPLIT_PATH.write_text(
        json.dumps({d.isoformat(): label for d, label in split.items()}, indent=2)
    )
    if trips is not None:
        trips.to_parquet(config.CLEAN_TRIPS_PATH)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def write_run_report(report, path):
    """Save the run report (settings plus every stage's counts) as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, default=_json_default))
    print(f"  Saved run report to {path}")


# ============================================================================
# Entry point
# ============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the bike-share RL datasets.")
    parser.add_argument("--counts", type=int, nargs="+", default=config.STATION_COUNTS,
                        help="Station-count conditions to build (default: all in config).")
    parser.add_argument("--refetch-gbfs", action="store_true",
                        help="Download a fresh GBFS snapshot even if one is saved.")
    parser.add_argument("--refetch-weather", action="store_true",
                        help="Download weather again even if a cache exists.")
    parser.add_argument("--save-trips", action="store_true",
                        help="Also save the cleaned trip table (large) as Parquet.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    config.validate_settings()
    report = {"settings": config.log_settings()}
    for folder in (config.RAW_DIR, config.PROCESSED_DIR, config.RESULTS_DIR,
                   config.FIGURES_DIR, config.MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    # ---- 1. Trips ----
    print("\n[1/8] Loading and cleaning trips")
    trip_files = find_trip_files(config.RAW_DIR, config.TRIP_FILE_PATTERNS,
                                 config.EXPECTED_FILE_COUNTS)
    raw_trips, raw_row_count = load_raw_trips(
        trip_files, config.TRIP_COLUMNS, config.TRIP_STRING_COLUMNS,
        config.TRIP_DATE_COLUMNS, config.EXPECTED_MONTH_ROWS,
    )
    assert_nyc_only(raw_trips, trip_files)
    trips, clean_stats = clean_trips(raw_trips, config.MIN_TRIP_SECONDS, config.MAX_TRIP_SECONDS)
    del raw_trips
    report["trips"] = {"raw_rows": raw_row_count, **clean_stats}
    print(f"  {clean_stats['rows_out']:,} trips kept ({clean_stats['pct_total']:.2f}% removed)")

    # ---- 2. Stations ----
    print("\n[2/8] Preparing the station table and crosswalk")
    if args.refetch_gbfs or not config.GBFS_SNAPSHOT_PATH.exists():
        fetch_gbfs_snapshot(config.GBFS_URL, config.GBFS_SNAPSHOT_PATH)
    stations = load_gbfs_snapshot(config.GBFS_SNAPSHOT_PATH)
    stations, nyc_stats = filter_nyc_stations(stations)
    stations, capacity_stats = flag_invalid_capacity(stations, config.MIN_VALID_CAPACITY)
    crosswalk, crosswalk_stats = build_crosswalk(trips, stations, config.MAX_COORDINATE_MATCH_METERS)
    report["stations"] = {"nyc_filter": nyc_stats, "capacity": capacity_stats,
                          "crosswalk": crosswalk_stats}
    print(f"  Crosswalk: {crosswalk_stats['match_rate_stations_pct']:.1f}% of stations, "
          f"{crosswalk_stats['match_rate_volume_pct']:.1f}% of trip volume matched")

    # ---- 3. Calendar and split ----
    print("\n[3/8] Building the day index and split")
    days = make_day_index(config.START_DATE, config.END_DATE)
    split = split_days(days, config.TRAIN_FRACTION, config.VAL_FRACTION, config.TEST_FRACTION)
    split_code = np.array([SPLIT_CODES[split[d]] for d in days], dtype=np.int8)
    report["split"] = dict(Counter(split.values()))

    # ---- 4. Station selection ----
    print("\n[4/8] Selecting stations")
    ev = compute_event_indices(trips, crosswalk, days)
    rank_mask = (split_code == SPLIT_CODES["train"]) if config.RANK_ON_TRAIN_DAYS_ONLY \
        else np.ones(len(days), dtype=bool)
    activity = compute_station_activity(ev, rank_mask)
    ordered_stations = select_stations(activity, max(args.counts))
    report["station_selection"] = {
        "ranked_on_train_days_only": config.RANK_ON_TRAIN_DAYS_ONLY,
        "usable_stations": int(len(activity)),
        "station_ids": list(ordered_stations),
    }

    # ---- 5. Weather ----
    print("\n[5/8] Preparing weather")
    if args.refetch_weather or not config.WEATHER_CACHE_PATH.exists():
        fetch_weather(config.WEATHER_STATION_ID, config.START_DATE, config.END_DATE,
                      config.WEATHER_CACHE_PATH)
    weather, weather_stats = clean_weather(
        config.WEATHER_CACHE_PATH, config.WEATHER_COLUMNS, config.WEATHER_FILL_ZERO_COLUMNS,
        config.LOCAL_TIMEZONE, config.WEATHER_INDEX_IS_UTC, config.START_DATE, config.END_DATE,
    )
    weather_grid, weather_names = weather_to_grid(weather, days)
    report["weather"] = weather_stats

    # ---- 6. One condition per station count ----
    print("\n[6/8] Building station-count conditions")
    for n_stations in args.counts:
        print(f"  - {n_stations} stations")
        condition, cond_stats = build_condition(
            n_stations, ev, stations, ordered_stations[:n_stations], days,
            split_code, weather_grid, weather_names,
        )
        validate_outputs(condition, cond_stats, trips, crosswalk, days)
        save_condition(condition, config.condition_path(n_stations))
        report[f"condition_{n_stations}"] = cond_stats
        print(f"    trips fully inside the set: {cond_stats['share_trips_fully_inside_pct']:.1f}%, "
              f"touching the set: {cond_stats['share_trips_touching_subset_pct']:.1f}%")

    # ---- 7. Shared tables ----
    print("\n[7/8] Saving tables")
    save_tables(crosswalk, stations, weather, split, trips if args.save_trips else None)

    # ---- 8. Report ----
    print("\n[8/8] Writing the run report")
    write_run_report(report, config.RUN_REPORT_PATH)
    print(f"\nDone. Outputs are in {config.PROCESSED_DIR}")
    return report


if __name__ == "__main__":
    main()
