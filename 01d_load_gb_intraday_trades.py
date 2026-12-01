"""
Load only the EPEX SPOT GB intraday continuous trades into PostgreSQL.

Usage (from the repository root): python 01d_load_gb_intraday_trades.py 2025 [2024 ...]

A subset of 01c_data_acquisition_gb.py: downloads the yearly trade archives from the
EPEX sFTP (EPEX_USER / EPEX_PW in .env; cached under data/epex_gb_raw/) and writes
them to INTRADAY_TRANSACTIONS_TABLE, replacing those years. No forecasts, day-ahead
prices or hourly CSV. Enough for the rolling intrinsic (02b, 03, 04c) when the other
inputs already exist, e.g. a feature file copied from another machine.

The database time zone must be Europe/Berlin (the intraday queries use local time).
"""

import logging
import os
import sys

from dotenv import load_dotenv
from sqlalchemy import create_engine

from src.data_acquisition.epex_sftp_gb.intraday_transactions_gb import (
    execute_etl_transactions_gb,
)
from src.shared.config import INTRADAY_TRANSACTIONS_TABLE, MARKET

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
load_dotenv()

if __name__ == "__main__":
    assert (
        MARKET == "GB"
    ), "Set MARKET = 'GB' in src/shared/config.py (or BESS_MARKET=GB)"
    if len(sys.argv) < 2:
        sys.exit("usage: python 01d_load_gb_intraday_trades.py YEAR [YEAR ...]")
    years = sorted(int(y) for y in sys.argv[1:])

    password = os.getenv("SQL_PASSWORD")
    database = create_engine(
        "postgresql+psycopg2://"
        f"{os.getenv('POSTGRES_USER')}{':' + password if password else ''}"
        f"@{os.getenv('POSTGRES_DB_HOST')}/{os.getenv('POSTGRES_DB_NAME')}"
    )
    execute_etl_transactions_gb(years, database, INTRADAY_TRANSACTIONS_TABLE)
    logging.info(
        f"Loaded intraday trades for {years} into {INTRADAY_TRANSACTIONS_TABLE}"
    )
