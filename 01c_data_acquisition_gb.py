"""
Data acquisition and ETL script for Great Britain (MARKET = "GB" in src/shared/config.py).

GB counterpart of 01b_data_acquisition.py. This script:
- Downloads EPEX SPOT GB day-ahead auction prices (hourly and half-hourly auctions) and
  intraday continuous trades from the EPEX market-data sFTP and writes them to PostgreSQL.
- Derives the ID-Full prices (VWAP of all continuous trades per delivery period).
- Fetches GB day-ahead demand, wind and solar forecasts from Elexon BMRS.
- Builds the hourly CSV used by the models (same layout as 01b's output).

Requires:
- EPEX_USER / EPEX_PW (in .env or the file named by EPEX_CREDENTIALS_FILE) and
  PostgreSQL connection details in .env.
- The database time zone set to Europe/Berlin (the intraday queries use Berlin local time).
"""

import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

from src.data_acquisition.elexon.elexon import fill_database_with_elexon_data
from src.data_acquisition.epex_sftp_gb.day_ahead_auction_gb import (
    execute_etl_day_ahead_prices_gb,
)
from src.data_acquisition.epex_sftp_gb.intraday_transactions_gb import (
    execute_etl_transactions_gb,
)
from src.data_acquisition.postgres_db.postgres_db_hooks import ThesisDBHook
from src.shared.config import (
    DA_PRICE,
    DA_PRICE_FORECAST,
    DATA_PATH_DA,
    END,
    FORECASTS_TABLE,
    INTRADAY_TRANSACTIONS_TABLE,
    LOAD_FORECAST,
    MARKET,
    PRICES_TABLE,
    PV_FORECAST,
    START,
    WIND_OFFSHORE_FORECAST,
    WIND_ONSHORE_FORECAST,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
load_dotenv()

assert MARKET == "GB", "Set MARKET = 'GB' in src/shared/config.py"

POSTGRES_USERNAME = os.getenv("POSTGRES_USER")
POSTGRES_DB_HOST = os.getenv("POSTGRES_DB_HOST")
POSTGRES_DB_NAME = os.getenv("POSTGRES_DB_NAME")
PASSWORD = os.getenv("SQL_PASSWORD")
password_for_url = f":{PASSWORD}" if PASSWORD else ""

start = START
end = END
# calendar years touched by [start - 1 day, end); the day before start feeds the
# price forecast. range(start.year, end.year) is empty when both fall in one year.
years = list(
    range(
        (start - pd.Timedelta(days=1)).year,
        (end - pd.Timedelta(nanoseconds=1)).year + 1,
    )
)

thesis_db_hook = ThesisDBHook(username=POSTGRES_USERNAME, hostname=POSTGRES_DB_HOST)
database = create_engine(
    f"postgresql+psycopg2://{POSTGRES_USERNAME}{password_for_url}@{POSTGRES_DB_HOST}/{POSTGRES_DB_NAME}"
)

# -------------------------------------------------------
# WRITE DATA INTO DATABASE

# Day-ahead auction prices (hourly and half-hourly auctions)
execute_etl_day_ahead_prices_gb(years, thesis_db_hook, PRICES_TABLE)

# Intraday continuous trades (half-hour products) and ID-Full prices
id_full = execute_etl_transactions_gb(years, database, INTRADAY_TRANSACTIONS_TABLE)
thesis_db_hook.upload_time_series(id_full, PRICES_TABLE)

# Day-ahead demand, wind and solar forecasts
fill_database_with_elexon_data(start, end, thesis_db_hook, FORECASTS_TABLE)

# -------------------------------------------------------
#  GET DATA AND STORE IN CSV

# Hourly day-ahead auction price; one extra day so the first day has a forecast
da_auction_prices_60 = thesis_db_hook.get_auction_prices(
    start=start - pd.Timedelta(days=1), end=end, id=DA_PRICE, table_name=PRICES_TABLE
)

# Price forecast known at gate closure: previous day's price for the same hour
da_price_forecast = da_auction_prices_60[DA_PRICE].shift(freq="24h").rename(
    DA_PRICE_FORECAST
)

id_full_prices = pd.concat(
    [
        thesis_db_hook.get_auction_prices(
            start=start, end=end, id=column, table_name=PRICES_TABLE
        )
        for column in ["id_full_h", "id_full_qh"]
    ],
    axis=1,
)

demand_df = thesis_db_hook.get_forecast(
    ids=[LOAD_FORECAST], start=start, end=end, table_name=FORECASTS_TABLE
)
vre_df = thesis_db_hook.get_forecast(
    ids=[PV_FORECAST, WIND_OFFSHORE_FORECAST, WIND_ONSHORE_FORECAST],
    start=start,
    end=end,
    table_name=FORECASTS_TABLE,
)

# Combine all data into one DataFrame
data = pd.concat(
    [da_auction_prices_60, da_price_forecast, demand_df, vre_df, id_full_prices], axis=1
)
data = data[(data.index >= start) & (data.index < end)]

# Resample the data into hourly frequency (mean)
data_hourly = data.resample("h").mean()
data_hourly.index.name = "time"

output_path = Path(DATA_PATH_DA).parent
if not os.path.exists(output_path):
    os.makedirs(output_path)

data_hourly.to_csv(DATA_PATH_DA)
logging.info(f"Hourly data written to {DATA_PATH_DA}")
