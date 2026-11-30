"""
ETL for EPEX SPOT Great Britain day-ahead auction prices (hourly and half-hourly auctions).

Files are wide: a "# ... Currency: GBP" comment line, a header, then one row per delivery
day with "Hour h" (hourly) or "Hour h Q1/Q2" (half-hourly) columns. Delivery days run
midnight to midnight CET/CEST. Clock changes are encoded by duplicate hour-3 columns:
3A is the first (summer-time) occurrence, 3B the second (winter-time) one; both are blank
on the spring clock change. Each column is mapped to its own UTC timestamp.
"""

import logging
import re
from pathlib import Path
from typing import List

import pandas as pd

from src.data_acquisition.epex_sftp_gb.sftp_download import download_day_ahead_prices
from src.data_acquisition.postgres_db.postgres_db_hooks import ThesisDBHook

CET = "Europe/Berlin"
PERIOD_COLUMN_RE = re.compile(r"(?i)^hour\s*(\d+)\s*([ab])?\s*(?:q\s*(\d))?\s*$")

# Database columns (GBP/MWh)
HOURLY_AUCTION_COLUMN = "epex_gb_60min_gbp_per_mwh"
HALF_HOURLY_AUCTION_COLUMN = "epex_gb_30min_gbp_per_mwh"


def _column_start_utc(day: pd.Timestamp, column: str) -> pd.Timestamp:
    """UTC start of the delivery period of a 'Hour h[A|B] [Qq]' column on CET day ``day``."""
    hour, occurrence, half = PERIOD_COLUMN_RE.match(column).groups()
    naive = day + pd.Timedelta(hours=int(hour) - 1, minutes=(int(half or 1) - 1) * 30)
    # 3A -> first (summer time) occurrence, 3B -> second (winter time) occurrence
    local = naive.tz_localize(
        CET, ambiguous=(occurrence or "a").lower() == "a", nonexistent="NaT"
    )
    return pd.NaT if local is pd.NaT else local.tz_convert("UTC")


def extract_day_ahead_prices(path: Path) -> pd.Series:
    """Melt one wide price file into a UTC-indexed series."""
    df = pd.read_csv(path, skiprows=1, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    period_columns = [c for c in df.columns if PERIOD_COLUMN_RE.match(c)]
    long = df.melt(
        id_vars="Delivery day", value_vars=period_columns, var_name="period"
    ).dropna(subset=["value"])
    long = long[long["value"].str.strip() != ""]
    days = pd.to_datetime(long["Delivery day"], format="%d/%m/%Y")
    long["time"] = [
        _column_start_utc(day, period) for day, period in zip(days, long["period"])
    ]
    long = long.dropna(subset=["time"])
    series = pd.Series(
        long["value"].astype(float).values,
        index=pd.DatetimeIndex(long["time"], name="time"),
    )
    return series[~series.index.duplicated()].sort_index()


def execute_etl_day_ahead_prices_gb(
    years: List[int], db_hook: ThesisDBHook, table_name: str
) -> None:
    """Download both day-ahead auctions for ``years`` and upsert them into ``table_name``."""
    files = download_day_ahead_prices(years)
    hourly = pd.concat([extract_day_ahead_prices(f) for f in files["hourly"]])
    half_hourly = pd.concat(
        [extract_day_ahead_prices(f) for f in files["half_hourly"]]
    )
    for name, series in [("hourly", hourly), ("half-hourly", half_hourly)]:
        logging.info(
            f"GB {name} day-ahead: {len(series)} prices, mean {series.mean():.2f} GBP/MWh"
        )
    df = pd.concat(
        {HOURLY_AUCTION_COLUMN: hourly, HALF_HOURLY_AUCTION_COLUMN: half_hourly}, axis=1
    )
    db_hook.upload_time_series(df, table_name)
