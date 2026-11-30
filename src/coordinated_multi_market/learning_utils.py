import torch.nn as nn
import joblib
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler

from src.shared.config import (
    START,
    END,
    DATA_PATH,
    COORDINATED_TRAIN_DATA_CSV,
    DA_PRICE,
    DA_PRICE_FORECAST,
    LOAD_FORECAST,
    PV_FORECAST,
    WIND_OFFSHORE_FORECAST,
    WIND_ONSHORE_FORECAST,
)


def load_input_data(write_test=False) -> tuple[pd.DataFrame, pd.DataFrame]:

    train_start = START.tz_convert("Europe/Berlin").date().isoformat()
    train_end = END.tz_convert("Europe/Berlin").date().isoformat()

    # feature file written by 04a_transform_data_for_coordinated_multi_market.py
    path = COORDINATED_TRAIN_DATA_CSV

    df_spot_train = pd.read_csv(
        os.path.join(
            DATA_PATH,
            path,
        ),
        index_col=0,
        parse_dates=True,
    )

    TRAIN_START = START
    TRAIN_END = END

    df_spot_train = df_spot_train[
        (df_spot_train.index > TRAIN_START) & (df_spot_train.index < TRAIN_END)
    ]

    # Step 1: Identify unique days (year-week pairs)
    df_spot_train["day"] = df_spot_train.index.to_period("d")  # Extract day information

    # Step 2: Randomly select a few days for the test set
    rng = np.random.default_rng(seed=42)  # Create a random generator with a seed
    test_days = rng.choice(df_spot_train["day"].unique(), size=5, replace=False)

    # Step 3: Split into train and test sets
    df_spot_test = df_spot_train[df_spot_train["day"].isin(test_days)]
    df_spot_train = df_spot_train[~df_spot_train["day"].isin(test_days)]

    # Drop the 'week' column (optional)
    df_spot_train = df_spot_train.drop(columns="day")
    df_spot_test = df_spot_test.drop(columns="day")

    if write_test == True:
        # store new df_spot_test
        df_spot_test.to_csv(
            os.path.join(
                DATA_PATH,
                COORDINATED_TRAIN_DATA_CSV.replace("df_spot_train", "df_spot_test"),
            ),
            date_format="%Y-%m-%dT%H:%M:%S%z",
        )

    # df_spot_train.index = df_spot_train.index.tz_convert("Europe/Berlin")
    # df_spot_test.index = df_spot_test.index.tz_convert("Europe/Berlin")

    return df_spot_train, df_spot_test


def prepare_input_data(
    df: pd.DataFrame, versioned_scaler_path: str
) -> dict[str, dict[str, np.array]]:
    scalable_features = df[
        [
            LOAD_FORECAST,
            PV_FORECAST,
            WIND_OFFSHORE_FORECAST,
            WIND_ONSHORE_FORECAST,
            "date_month",
            "day_of_week",
            "wind_forecast_daily_mean",
            "wind_forecast_daily_std",
            "spread_id_full_da_qh_mean",
            "spread_id_full_da_qh_std",
            "spread_id_full_da_qh_min",
            "spread_id_full_da_qh_max",
        ]
    ].copy()
    scaler = MinMaxScaler()
    scaler.fit(scalable_features)
    features_scaled = scaler.transform(scalable_features)
    df_scaled = pd.DataFrame(
        features_scaled, columns=scalable_features.columns, index=df.index
    )
    joblib.dump(scaler, os.path.join(versioned_scaler_path, "scaler.pkl"))
    df = pd.concat(
        [
            df_scaled,
            df[
                [
                    DA_PRICE,
                    DA_PRICE_FORECAST,
                ]
            ],
        ],
        axis=1,
    )

    input_dict = {}
    days = np.unique(df.index.date)
    for day in days:
        if df.loc[day.isoformat()][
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
                "spread_id_full_da_qh_mean",
                "spread_id_full_da_qh_std",
                "spread_id_full_da_qh_min",
                "spread_id_full_da_qh_max",
            ]
        ].isna().any().any() or df.loc[day.isoformat()][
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
                "spread_id_full_da_qh_mean",
                "spread_id_full_da_qh_std",
                "spread_id_full_da_qh_min",
                "spread_id_full_da_qh_max",
            ]
        ].shape != (
            24,
            14,
        ):
            continue

        input_dict.update(
            {
                day.isoformat(): {
                    "price_forecast": np.array(
                        df.loc[day.isoformat()][DA_PRICE_FORECAST]
                        .astype(np.float32)
                        .values
                    ),
                    "price_realized": np.array(
                        df.loc[day.isoformat()][DA_PRICE]
                        .astype(np.float32)
                        .values
                    ),
                    PV_FORECAST: np.array(
                        df.loc[day.isoformat()][PV_FORECAST]
                        .astype(np.float32)
                        .values
                    ),
                    WIND_ONSHORE_FORECAST: np.array(
                        df.loc[day.isoformat()][
                            WIND_ONSHORE_FORECAST
                        ]
                        .astype(np.float32)
                        .values
                    ),
                    WIND_OFFSHORE_FORECAST: np.array(
                        df.loc[day.isoformat()][
                            WIND_OFFSHORE_FORECAST
                        ]
                        .astype(np.float32)
                        .values
                    ),
                    LOAD_FORECAST: np.array(
                        df.loc[day.isoformat()][
                            LOAD_FORECAST
                        ]
                        .astype(np.float32)
                        .values
                    ),
                    "date_month": np.array(
                        df.loc[day.isoformat()]["date_month"].astype(np.float32).values
                    ),
                    "day_of_week": np.array(
                        df.loc[day.isoformat()]["day_of_week"].astype(np.float32).values
                    ),
                    "wind_forecast_daily_mean": np.array(
                        df.loc[day.isoformat()]["wind_forecast_daily_mean"]
                        .astype(np.float32)
                        .values
                    ),
                    "wind_forecast_daily_std": np.array(
                        df.loc[day.isoformat()]["wind_forecast_daily_std"]
                        .astype(np.float32)
                        .values
                    ),
                    "spread_id_full_da_mean": np.array(
                        df.loc[day.isoformat()]["spread_id_full_da_qh_mean"]
                        .astype(np.float32)
                        .values
                    ),
                    "spread_id_full_da_std": np.array(
                        df.loc[day.isoformat()]["spread_id_full_da_qh_std"]
                        .astype(np.float32)
                        .values
                    ),
                    "spread_id_full_da_min": np.array(
                        df.loc[day.isoformat()]["spread_id_full_da_qh_min"]
                        .astype(np.float32)
                        .values
                    ),
                    "spread_id_full_da_max": np.array(
                        df.loc[day.isoformat()]["spread_id_full_da_qh_max"]
                        .astype(np.float32)
                        .values
                    ),
                    "timestamps": np.array(df.loc[day.isoformat()].index.values),
                }
            }
        )
    return input_dict


# Define a linear learning rate schedule
def linear_schedule(initial_value):
    """
    Returns a function that computes the learning rate linearly decaying
    from `initial_value` to 0 based on progress remaining.
    """

    def schedule(progress_remaining):
        return progress_remaining * initial_value

    return schedule


def orthogonal_weight_init(module):
    """
    Custom weight initialization using orthogonal initialization.
    Applies orthogonal initialization to linear layers and zeros to biases.
    """
    if isinstance(module, nn.Linear):  # Apply only to Linear layers
        nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.zeros_(module.bias)  # Initialize biases to 0
