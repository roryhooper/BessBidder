"""
ETL for EPEX SPOT Great Britain intraday continuous trades (2020 onwards).

Produces the same table schema as the DE ETL (``transactions_intraday_de``): one row per
delivery period and execution minute with the volume-weighted price, volume and trade
count, so the rolling intrinsic strategies can query it unchanged. GB trades half-hour
products, so only ``GB_Half_Hour_Power`` is loaded (other contracts overlap in time).

Format handling (earlier years ship as .xls files in other layouts and are not supported):
- 2020: daily .csv, "Quantity (MW)" -> converted to MWh with the contract length.
- 2021-2022: both a .csv and a .csv.zip per day -> only the .csv.zip is read.
- 2023+: daily .csv.zip (nested zip), volume already in MWh.
- Every trade appears as a BUY and a SELL leg -> only the BUY leg is kept.
- Some daily files start with a "#" comment line.
- Archives contain a few trades delivering in neighbouring years -> filtered by delivery year.

Also derives the ID-Full price (VWAP of all continuous trades of a delivery period) for
half-hour products (``id_full_qh``) and hourly products (``id_full_h``).

Check values for 2020: 1,743,044 half-hour trades; 17,557 of 17,568 half-hours traded;
mean half-hour VWAP 33.8 GBP/MWh.
"""

import io
import logging
import re
import zipfile
from pathlib import Path
from typing import List

import pandas as pd
from sqlalchemy import Engine, text

from src.data_acquisition.epex_sftp_gb.sftp_download import (
    TRANSACTIONS_RE,
    download_intraday_transactions,
)

HALF_HOUR_PRODUCT = "GB_Half_Hour_Power"
HOUR_PRODUCT = "GB_Hour_Power"
DATE_RE = re.compile(r"(\d{8})")

# column aliases across the 2020 and 2021+ file generations
COLUMN_ALIASES = {
    "tradeid": ["TradeId", "TradeID"],
    "product": ["Product"],
    "deliverystart": ["DeliveryStart", "Delivery Start"],
    "deliveryend": ["DeliveryEnd", "Delivery End"],
    "executiontime": ["ExecutionTime", "Execution time"],
    "side": ["Side"],
    "price": ["Price"],
    "volume": ["Volume", "Quantity (MW)"],
    "volumeunit": ["VolumeUnit"],
    "currency": ["Currency"],
}


def _daily_files(archive: zipfile.ZipFile) -> List[str]:
    """One member per trading day; the nested .csv.zip wins where a day ships twice."""
    rank = {".csv.zip": 0, ".csv": 1}
    best = {}
    for name in archive.namelist():
        ext = ".csv.zip" if name.endswith(".csv.zip") else ".csv" if name.endswith(".csv") else None
        if ext is None:
            continue
        key = DATE_RE.search(name).group(1)
        if key not in best or rank[ext] < best[key][0]:
            best[key] = (rank[ext], name)
    return [name for _, name in sorted(best.values(), key=lambda x: x[1])]


def extract_data_from_daily_file(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    """Read one daily trade file into a DataFrame with normalised column names."""
    raw = archive.read(name)
    if name.endswith(".csv.zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as inner:
            raw = inner.read(next(n for n in inner.namelist() if n.endswith(".csv")))
    skip = 1 if raw.lstrip()[:1] == b"#" else 0
    df = pd.read_csv(io.BytesIO(raw), skiprows=skip, dtype=str)

    columns = {}
    for target, aliases in COLUMN_ALIASES.items():
        source = next((a for a in aliases if a in df.columns), None)
        if source is not None:
            columns[target] = df[source]
    out = pd.DataFrame(columns)
    out["volume_in_mw"] = "Quantity (MW)" in df.columns
    return out


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise one daily file to one row per trade (BUY leg) with volumes in MWh."""
    df = df[df["side"].str.upper() == "BUY"].drop_duplicates("tradeid").copy()
    for column in ["deliverystart", "deliveryend", "executiontime"]:
        df[column] = pd.to_datetime(df[column], utc=True, format="ISO8601")
    df["price"] = pd.to_numeric(df["price"])
    df["volume"] = pd.to_numeric(df["volume"])

    # MW -> MWh with the contract length (2020 files, or any file stating MW)
    in_mw = df["volume_in_mw"]
    if "volumeunit" in df.columns:
        in_mw = in_mw | (df["volumeunit"].str.upper() == "MW")
    hours = (df["deliveryend"] - df["deliverystart"]).dt.total_seconds() / 3600
    df.loc[in_mw, "volume"] = df.loc[in_mw, "volume"] * hours[in_mw]
    df["volumeunit"] = "MWH"
    if "currency" not in df.columns:
        df["currency"] = "GBP"
    df["side"] = "BUY"
    return df.dropna(subset=["deliverystart", "executiontime", "price", "volume"])


def aggregate_per_execution_minute(trades: pd.DataFrame) -> pd.DataFrame:
    """Same aggregation as the DE ETL: per delivery period and execution minute."""
    df = trades[trades["product"] == HALF_HOUR_PRODUCT].copy()
    df["executiontime"] = df["executiontime"].dt.floor("min")
    df["price_volume"] = df["price"] * df["volume"]
    grouped = (
        df.groupby(["deliverystart", "executiontime"])
        .agg(
            price_volume=("price_volume", "sum"),
            volume=("volume", "sum"),
            trade_count=("tradeid", "size"),
            tradeid=("tradeid", "first"),
            side=("side", "first"),
            deliveryend=("deliveryend", "first"),
            product=("product", "first"),
            volumeunit=("volumeunit", "first"),
            currency=("currency", "first"),
        )
        .reset_index()
    )
    grouped["weighted_avg_price"] = grouped["price_volume"] / grouped["volume"]
    grouped["tradeid"] = pd.to_numeric(grouped["tradeid"])
    return grouped[
        [
            "deliverystart",
            "executiontime",
            "weighted_avg_price",
            "volume",
            "trade_count",
            "tradeid",
            "side",
            "deliveryend",
            "product",
            "volumeunit",
            "currency",
        ]
    ]


def _price_volume_per_delivery(trades: pd.DataFrame, product: str) -> pd.DataFrame:
    df = trades[trades["product"] == product]
    return (
        df.assign(price_volume=df["price"] * df["volume"])
        .groupby("deliverystart")[["price_volume", "volume"]]
        .sum()
    )


def load_data(df: pd.DataFrame, database: Engine, table_name: str) -> None:
    with database.begin() as conn:
        df.to_sql(table_name, conn, chunksize=10000, if_exists="append", index=False)


def _delete_year(database: Engine, table_name: str, year: int) -> None:
    """Make re-runs idempotent: drop rows of ``year`` before loading it again."""
    with database.begin() as conn:
        exists = conn.execute(
            text("SELECT to_regclass(:t) IS NOT NULL"), {"t": table_name}
        ).scalar()
        if exists:
            conn.execute(
                text(
                    f"DELETE FROM {table_name} WHERE deliverystart >= :start "
                    "AND deliverystart < :end"
                ),
                {
                    "start": pd.Timestamp(year=year, month=1, day=1, tz="UTC"),
                    "end": pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC"),
                },
            )


def _create_indexes(database: Engine, table_name: str) -> None:
    """The rolling intrinsic queries filter on execution and delivery time."""
    with database.begin() as conn:
        conn.execute(
            text(
                f"CREATE INDEX IF NOT EXISTS {table_name}_executiontime_idx "
                f"ON {table_name} (executiontime, deliverystart)"
            )
        )


def execute_etl_transactions_gb(
    years: List[int], database: Engine, table_name: str
) -> pd.DataFrame:
    """Load GB half-hour trades for ``years`` into ``table_name``.

    Returns the ID-Full prices (``id_full_qh`` per half-hour, ``id_full_h`` per hour,
    UTC index ``time``).
    """
    archives = {
        int(TRANSACTIONS_RE.match(p.name).group(1)): p
        for p in download_intraday_transactions(years)
    }
    id_full = []
    for year in years:
        _delete_year(database, table_name, year)
        sums = {HALF_HOUR_PRODUCT: [], HOUR_PRODUCT: []}
        trade_count = 0
        with zipfile.ZipFile(archives[year]) as archive:
            files = _daily_files(archive)
            for idx, name in enumerate(files):
                trades = transform_data(extract_data_from_daily_file(archive, name))
                trades = trades[trades["deliverystart"].dt.year == year]
                trade_count += (trades["product"] == HALF_HOUR_PRODUCT).sum()
                load_data(aggregate_per_execution_minute(trades), database, table_name)
                for product in sums:
                    sums[product].append(_price_volume_per_delivery(trades, product))
                if (idx + 1) % 50 == 0:
                    logging.info(f"{year}: processed {idx + 1}/{len(files)} daily files")

        vwaps = {}
        for product, column in [
            (HALF_HOUR_PRODUCT, "id_full_qh"),
            (HOUR_PRODUCT, "id_full_h"),
        ]:
            totals = pd.concat(sums[product]).groupby(level=0).sum()
            vwaps[column] = totals["price_volume"] / totals["volume"]
        year_id_full = pd.concat(vwaps, axis=1)
        year_id_full.index.name = "time"
        id_full.append(year_id_full)
        hh = year_id_full["id_full_qh"].dropna()
        logging.info(
            f"{year}: {trade_count:,} half-hour trades, {len(hh):,} half-hours traded, "
            f"mean ID-Full {hh.mean():.2f} GBP/MWh"
        )

    _create_indexes(database, table_name)
    return pd.concat(id_full).sort_index()
