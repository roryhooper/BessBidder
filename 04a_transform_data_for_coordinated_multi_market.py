import os.path
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from src.shared.config import (
    COORDINATED_TRAIN_DATA_CSV,
    DA_PRICE,
    DA_PRICE_FORECAST,
    DATA_PATH,
    DATA_PATH_DA,
    END,
    HOLIDAY_COUNTRY,
    LOAD_FORECAST,
    PV_FORECAST,
    START,
    WIND_OFFSHORE_FORECAST,
    WIND_ONSHORE_FORECAST,
)

TRAIN_START = START
TRAIN_END = END

ZEITUMSTELLUNGEN = [
    "2019-03-31T00:00:00+01:00",
    "2019-10-27T00:00:00+02:00",
    "2020-03-29T00:00:00+01:00",
    "2020-10-25T00:00:00+02:00",
    "2021-03-28T00:00:00+01:00",
    "2021-10-31T00:00:00+02:00",
    "2022-03-27T00:00:00+01:00",
    "2022-10-30T00:00:00+02:00",
    "2023-03-26T00:00:00+01:00",
    "2023-10-29T00:00:00+02:00",
]


def make_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["date_month"] = df.index.month
    # df["date_month_sin"] = np.sin(2 * np.pi * df["date_month"] / 12)
    # df["date_month_cos"] = np.cos(2 * np.pi * df["date_month"] / 12)

    ger_holidays = holidays.country_holidays(
        HOLIDAY_COUNTRY, years=range(START.year, END.year + 1)
    )
    ger_holidays = list(ger_holidays.keys())

    holiday_dates = np.isin(df.index.date, ger_holidays)
    df["day_of_week"] = df.index.day_of_week
    df.loc[holiday_dates, "day_of_week"] = 6

    # df.drop(columns=["date_month"], inplace=True)
    return df


def derive_daily_wind_forecast_stats(df: pd.DataFrame) -> pd.DataFrame:
    wind_forecast_sum = df[
        [
            WIND_ONSHORE_FORECAST,
            WIND_OFFSHORE_FORECAST,
        ]
    ].sum(axis=1)

    daily_stats = wind_forecast_sum.resample("D").agg(["mean", "std"])

    df["wind_forecast_daily_mean"] = daily_stats["mean"].reindex(
        df.index, method="ffill"
    )
    df["wind_forecast_daily_std"] = daily_stats["std"].reindex(df.index, method="ffill")

    return df


def calculate_id_da_spread_and_stats(df: pd.DataFrame) -> pd.DataFrame:
    spread_id_full_da_h = df["id_full_h"] - df[DA_PRICE]
    daily_stats_h = (
        spread_id_full_da_h.resample("D").agg(["mean", "std", "min", "max"]).shift(1)
    )
    spread_id_full_da_qh = df["id_full_qh"] - df[DA_PRICE]
    daily_stats_qh = (
        spread_id_full_da_qh.resample("D").agg(["mean", "std", "min", "max"]).shift(1)
    )
    df["spread_id_full_da_h_mean"] = daily_stats_h["mean"].reindex(
        df.index, method="ffill"
    )
    df["spread_id_full_da_h_std"] = daily_stats_h["std"].reindex(
        df.index, method="ffill"
    )
    df["spread_id_full_da_h_min"] = daily_stats_h["min"].reindex(
        df.index, method="ffill"
    )
    df["spread_id_full_da_h_max"] = daily_stats_h["max"].reindex(
        df.index, method="ffill"
    )
    df["spread_id_full_da_qh_mean"] = daily_stats_qh["mean"].reindex(
        df.index, method="ffill"
    )
    df["spread_id_full_da_qh_std"] = daily_stats_qh["std"].reindex(
        df.index, method="ffill"
    )
    df["spread_id_full_da_qh_min"] = daily_stats_qh["min"].reindex(
        df.index, method="ffill"
    )
    df["spread_id_full_da_qh_max"] = daily_stats_qh["max"].reindex(
        df.index, method="ffill"
    )
    return df


def create_dataframes():
    df = pd.read_csv(
        DATA_PATH_DA,
        index_col=0,
        parse_dates=True,
    ).ffill(limit=2)  # fill short gaps only; days with longer gaps are dropped below
    df.index = df.index.tz_convert("Europe/Berlin")

    # id_full_h only feeds the hourly spread statistics, which the RL agent does not
    # use; GB hourly contracts are rarely traded, so it is not required to be complete
    required = df.drop(columns=["id_full_h"])
    missing_days = np.unique(
        [x.date() for x in required[required.isna().any(axis=1)].index]
    )

    df = df[~df.index.to_series().apply(lambda x: x.date()).isin(missing_days)]

    df = df[(df.index >= START) & (df.index < END)].copy()

    df = make_time_features(df)
    df = derive_daily_wind_forecast_stats(df)
    df = calculate_id_da_spread_and_stats(df)

    df_spot_train = df.loc[TRAIN_START:TRAIN_END][
        [
            DA_PRICE,
            DA_PRICE_FORECAST,
            LOAD_FORECAST,
            PV_FORECAST,
            WIND_OFFSHORE_FORECAST,
            WIND_ONSHORE_FORECAST,
            "date_month",
            "day_of_week",
            "wind_forecast_daily_mean",
            "wind_forecast_daily_std",
            "spread_id_full_da_h_mean",
            "spread_id_full_da_h_std",
            "spread_id_full_da_h_min",
            "spread_id_full_da_h_max",
            "spread_id_full_da_qh_mean",
            "spread_id_full_da_qh_std",
            "spread_id_full_da_qh_min",
            "spread_id_full_da_qh_max",
        ]
    ]

    df_spot_train.index = df_spot_train.index.tz_convert("utc")

    output_path = DATA_PATH
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # named after the configured horizon so 04b/04c find it (see config.py)
    df_spot_train.to_csv(Path(output_path, COORDINATED_TRAIN_DATA_CSV))


if __name__ == "__main__":
    create_dataframes()
