"""Loading the saved array files produced by the data pipeline."""

from pathlib import Path

import numpy as np


def load_condition(path) -> dict:
    """
    Load one station-count condition saved by scripts/data_pipeline.py.

    Output: dict of NumPy arrays with these keys
        departures      int32 [days, bins, stations]
        arrivals        int32 [days, bins, stations]
        capacity        int32 [stations]
        weather         float32 [days, bins, weather_features]
        weather_names   str   [weather_features]
        split_code      int8  [days]   (0 = train, 1 = val, 2 = test)
        station_ids     str   [stations]
        station_names   str   [stations]
        day_dates       str   [days]   (ISO dates)
        lat, lon        float64 [stations]
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m scripts.data_pipeline` first."
        )
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}
