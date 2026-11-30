"""
GB day-ahead demand, wind and solar forecasts from the Elexon BMRS Insights API
(public, no API key). GB counterpart of the ENTSO-E forecasts used for DE.

Only day-ahead issues are used:
- Demand: Elexon "NDF" national demand forecast, the ~08:45 UK time issue of each day
  (covers 05:00 next day to 05:00 the day after), i.e. published before the 09:20 gate
  closure of the hourly day-ahead auction. NDF history starts in mid-2021.
- Wind onshore/offshore and solar: Elexon "DGWS" (ENTSO-E B1440 day-ahead wind and
  solar forecast), issued ~16:45 UTC for the next UTC day. Like the ENTSO-E forecasts in
  the DE study, this is published after the day-ahead gate closure.
Elexon has no day-ahead issue on some days; those periods are left empty.
Values are MW per half-hour, UTC index ``time``.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

import pandas as pd
import requests

from src.data_acquisition.postgres_db.postgres_db_hooks import ThesisDBHook

BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1/datasets"
LONDON = "Europe/London"
NDF_START = pd.Timestamp("2021-06-01")

LOAD_FORECAST_COLUMN = "load_forecast_d_minus_1_0845_gb_mw"
RENEWABLE_FORECAST_COLUMNS = {
    "Solar": "pv_forecast_d_minus_1_1645_gb_mw",
    "Wind Offshore": "wind_offshore_forecast_d_minus_1_1645_gb_mw",
    "Wind Onshore": "wind_onshore_forecast_d_minus_1_1645_gb_mw",
}


def _get(dataset: str, publish_from: pd.Timestamp, publish_to: pd.Timestamp) -> List[dict]:
    params = {
        "publishDateTimeFrom": publish_from.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "publishDateTimeTo": publish_to.tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "format": "json",
    }
    for attempt in range(6):
        try:
            response = requests.get(f"{BASE_URL}/{dataset}", params=params, timeout=60)
            if response.status_code == 200:
                return response.json()["data"]
        except requests.RequestException as e:
            logging.warning(f"Elexon {dataset} request failed: {e}")
        time.sleep(2**attempt)
    raise RuntimeError(f"Elexon {dataset} request failed: {params}")


def _demand_forecast_for_day(publish_day: pd.Timestamp) -> pd.DataFrame:
    """Day-ahead national demand forecast issued on publish_day at ~08:45 UK time.

    That issue covers 05:00 on publish_day + 1 to 05:00 on publish_day + 2 (the other
    half-hourly issues only roll forward to the next morning). It is the issue with the
    longest horizon published before the 09:20 day-ahead gate closure.
    """
    start = (publish_day + pd.Timedelta(hours=7)).tz_localize(LONDON)
    rows = pd.DataFrame(_get("NDF", start, start + pd.Timedelta(hours=2, minutes=15)))
    if rows.empty:
        return rows
    rows = rows[rows["boundary"] == "N"]
    horizon = rows.groupby("publishTime")["startTime"].max()
    return rows[rows["publishTime"] == horizon.idxmax()]


def _renewables_forecast_for_day(publish_day: pd.Timestamp) -> pd.DataFrame:
    """Day-ahead wind and solar forecast issued on publish_day (~16:45 UTC).

    Each issue covers the next UTC day (00:00 to 23:30 UTC).
    """
    start = (publish_day + pd.Timedelta(hours=15)).tz_localize(LONDON)
    rows = pd.DataFrame(_get("DGWS", start, start + pd.Timedelta(hours=4)))
    if rows.empty:
        return rows
    return rows[rows["processType"] == "Day ahead"]


def _fetch(function, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Run ``function`` for every publication day covering deliveries in [start, end)."""
    publish_days = pd.date_range(
        start.tz_convert(LONDON).normalize().tz_localize(None) - pd.Timedelta(days=2),
        end.tz_convert(LONDON).normalize().tz_localize(None),
        freq="D",
    )
    with ThreadPoolExecutor(max_workers=4) as executor:
        frames = list(executor.map(function, publish_days))
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def get_demand_forecast_day_ahead(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows = _fetch(_demand_forecast_for_day, max(start, NDF_START.tz_localize(LONDON)), end)
    rows["time"] = pd.to_datetime(rows["startTime"], utc=True)
    df = (
        rows.sort_values("publishTime")
        .drop_duplicates("time", keep="last")
        .set_index("time")[["demand"]]
        .rename(columns={"demand": LOAD_FORECAST_COLUMN})
        .astype(float)
    )
    return df.sort_index()


def get_variable_renewables_forecast_day_ahead(
    start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    rows = _fetch(_renewables_forecast_for_day, start, end)
    rows["time"] = pd.to_datetime(rows["startTime"], utc=True)
    rows = rows.sort_values("publishTime").drop_duplicates(
        ["time", "psrType"], keep="last"
    )
    df = rows.pivot(index="time", columns="psrType", values="quantity")
    df = df.rename(columns=RENEWABLE_FORECAST_COLUMNS)[
        list(RENEWABLE_FORECAST_COLUMNS.values())
    ].astype(float)
    df.columns.name = None
    return df.sort_index()


def fill_database_with_elexon_data(
    start: pd.Timestamp, end: pd.Timestamp, db_hook: ThesisDBHook, table_name: str
) -> None:
    demand_df = get_demand_forecast_day_ahead(start, end)
    vre_df = get_variable_renewables_forecast_day_ahead(start, end)
    for name, df in [("demand", demand_df), ("wind/solar", vre_df)]:
        logging.info(
            f"Elexon {name} forecasts: {len(df)} half-hours "
            f"({df.index.min()} to {df.index.max()})"
        )
    db_hook.upload_time_series(pd.concat([demand_df, vre_df], axis=1), table_name)
