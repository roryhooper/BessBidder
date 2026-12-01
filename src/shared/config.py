import os
import pandas as pd
from pathlib import Path

# GENERAL TECHNICAL CONFIGURATION

# Config file for parameters of the case study
C_RATE = 1
RTE = 0.86
MAX_CYCLES_PER_YEAR = 365
MAX_CYCLES_PER_DAY = 1


# Rolling Intrinsic specific
BUCKET_SIZE = 15
MIN_TRADES = 10

# ----------------------------------------------
# MARKET CONFIGURATION
# "DE": original study (ENTSO-E prices/forecasts, EPEX DE intraday trades).
# "GB": EPEX SPOT Great Britain prices and intraday trades (see EPEX_GB_RETRIEVAL.md),
#       Elexon BMRS day-ahead demand, wind and solar forecasts.
# BESS_MARKET, BESS_START and BESS_END (YYYY-MM-DD, Europe/Berlin, END exclusive)
# override the defaults below without editing this file (used by slurm/run.sbatch).
MARKET = os.getenv("BESS_MARKET", "GB")

MARKET_SETTINGS = {
    "DE": {
        "start": pd.Timestamp(year=2019, month=1, day=1, tz="Europe/Berlin"),
        "end": pd.Timestamp(year=2024, month=1, day=1, tz="Europe/Berlin"),
        "prices_table": "entsoe_prices",
        "forecasts_table": "entsoe_forecasts",
        "intraday_transactions_table": "transactions_intraday_de",
        "intraday_product_minutes": 15,
        "da_price": "epex_spot_60min_de_lu_eur_per_mwh",
        # price known before day-ahead gate closure (earlier EXAA auction)
        "da_price_forecast": "exaa_15min_de_lu_eur_per_mwh",
        "load_forecast": "load_forecast_d_minus_1_1000_total_de_lu_mw",
        "pv_forecast": "pv_forecast_d_minus_1_1000_de_lu_mw",
        "wind_offshore_forecast": "wind_offshore_forecast_d_minus_1_1000_de_lu_mw",
        "wind_onshore_forecast": "wind_onshore_forecast_d_minus_1_1000_de_lu_mw",
        "holiday_country": "DE",
        # reward normaliser: average daily intraday profit of the naive (standalone
        # rolling intrinsic) strategy, in currency per day (original study value)
        "reward_scale": 85.0,
        "currency_symbol": "€",
        # time zone for time-of-day axes in figures
        "display_timezone": "Europe/Berlin",
        "display_timezone_label": "CET",
        "coordinated_data_path": Path("data", "simplified_data_jan_with_exaa_and_id_full"),
    },
    "GB": {
        # day-ahead CSVs start in 2020 and the price forecast needs the previous day.
        # Full study horizon: 2020-01-02 to 2024-01-01. Currently a 10-day test window.
        "start": pd.Timestamp(year=2025, month=3, day=1, tz="Europe/Berlin"),
        "end": pd.Timestamp(year=2025, month=3, day=11, tz="Europe/Berlin"),
        "prices_table": "epex_gb_prices",
        "forecasts_table": "elexon_forecasts",
        "intraday_transactions_table": "transactions_intraday_gb",
        # GB continuous trades half-hour products
        "intraday_product_minutes": 30,
        # hourly day-ahead auction (gate closure ~09:20 UK time)
        "da_price": "epex_gb_60min_gbp_per_mwh",
        # no public GB price forecast exists: previous day's hourly auction price
        "da_price_forecast": "epex_gb_60min_d_minus_1_gbp_per_mwh",
        "load_forecast": "load_forecast_d_minus_1_0845_gb_mw",
        "pv_forecast": "pv_forecast_d_minus_1_1645_gb_mw",
        "wind_offshore_forecast": "wind_offshore_forecast_d_minus_1_1645_gb_mw",
        "wind_onshore_forecast": "wind_onshore_forecast_d_minus_1_1645_gb_mw",
        "holiday_country": "GB",
        # mean daily profit of 02b (standalone rolling intrinsic) over the coordinated
        # training months, 2024-03-01 to 2024-12-31 (306 days). Mar 2024-Feb 2025 (365
        # days) gives 50.33, but Jan-Feb 2025 is the 60-day test period.
        "reward_scale": 47.23,
        "currency_symbol": "£",
        # figures show UK local time; simulation days stay Europe/Berlin
        "display_timezone": "Europe/London",
        "display_timezone_label": "UK time",
        "coordinated_data_path": Path("data", "coordinated_multi_market_gb"),
    },
}

_MARKET = MARKET_SETTINGS[MARKET]
PRICES_TABLE = _MARKET["prices_table"]
FORECASTS_TABLE = _MARKET["forecasts_table"]
INTRADAY_TRANSACTIONS_TABLE = _MARKET["intraday_transactions_table"]
INTRADAY_PRODUCT_MINUTES = _MARKET["intraday_product_minutes"]
INTRADAY_PRODUCTS_PER_HOUR = 60 // INTRADAY_PRODUCT_MINUTES
DA_PRICE = _MARKET["da_price"]
DA_PRICE_FORECAST = _MARKET["da_price_forecast"]
LOAD_FORECAST = _MARKET["load_forecast"]
PV_FORECAST = _MARKET["pv_forecast"]
WIND_OFFSHORE_FORECAST = _MARKET["wind_offshore_forecast"]
WIND_ONSHORE_FORECAST = _MARKET["wind_onshore_forecast"]
HOLIDAY_COUNTRY = _MARKET["holiday_country"]
# divides day-ahead and intraday rewards in 04b (BESS_REWARD_SCALE overrides)
REWARD_SCALE = float(os.getenv("BESS_REWARD_SCALE") or _MARKET["reward_scale"])
CURRENCY_SYMBOL = _MARKET["currency_symbol"]
DISPLAY_TIMEZONE = _MARKET["display_timezone"]
DISPLAY_TIMEZONE_LABEL = _MARKET["display_timezone_label"]

# Define model horizon
START = (
    pd.Timestamp(os.environ["BESS_START"], tz="Europe/Berlin")
    if os.getenv("BESS_START")
    else _MARKET["start"]
)
END = (
    pd.Timestamp(os.environ["BESS_END"], tz="Europe/Berlin")
    if os.getenv("BESS_END")
    else _MARKET["end"]
)

# Coordinated multi-market (04b/04c): if set (BESS_TEST_START, YYYY-MM-DD), days from
# TEST_START to END are the held-out test set and training uses START to TEST_START.
# If None, 5 random days of the window are held out, as in the original study.
TEST_START = (
    pd.Timestamp(os.environ["BESS_TEST_START"], tz="Europe/Berlin")
    if os.getenv("BESS_TEST_START")
    else None
)

# ----------------------------------------------
# MODELLING CONFIGURATIONS

# 02 SINGLE MARKET CONFIGURATION

OUTPUT_DIR_DA = os.path.join("output", "myopic_multi_market", "day_ahead_milp")
FILENAME_DA = "11-12.2020_ACM.csv"
# hourly input data written by the data acquisition script (01b / 01c)
DATA_PATH_DA = Path(
    "data",
    f"data_{START.date().isoformat()}_{END.date().isoformat()}_hourly.csv",
)


# 03 MYOPIC MULTI-MARKET CONFIGURATION

# Should naturally be the same as OUTPUT_DIR_DA, but is separated in case different results should be used
INPUT_DIR_DA = os.path.join(OUTPUT_DIR_DA, FILENAME_DA)
LOGGING_PATH_MYOPIC = Path("output/myopic_multi_market/")

# 04 COORDINATED MULTI-MARKET CONFIGURATION
SEED = 42
# 04b: total PPO steps, and the step from which rolling intrinsic rewards are added
# (day-ahead-only warm-up before it). BESS_TRAINING_STEPS / BESS_RI_START_STEPS override.
TRAINING_STEPS_INTELLIGENT = int(os.getenv("BESS_TRAINING_STEPS", 300000))
RI_REWARD_START_STEPS = int(os.getenv("BESS_RI_START_STEPS", 200000))
TRAINING_STEPS_BASIC = 300000

DATA_PATH = _MARKET["coordinated_data_path"]
# feature file written by 04a and read for training/testing (04b/04c)
COORDINATED_TRAIN_DATA_CSV = (
    f"df_spot_train_{START.date().isoformat()}_"
    f"{(END - pd.Timedelta(days=1)).date().isoformat()}_with_features_utc.csv"
)

COORDINATED_MODEL_NAME_QH = "model_intelligent_quarterhourly_products"
TRAIN_CSV_NAME = "basic_battery_dam_train_log_v3.csv"
TEST_CSV_NAME = "basic_battery_dam_test_log_v3.csv"

COORDINATED_STACKED_RI_QH_TRAINING_OUTPUT_CSV = (
    "output_ri_qh_intelligent_stacking_training.csv"
)
COORDINATED_STACKED_RI_H_TRAINING_OUTPUT_CSV = (
    "output_ri_h_intelligent_stacking_training.csv"
)


LOGGING_PATH_COORDINATED = os.path.join("output", "coordinated_multi_market", "logging")
TENSORBOARD_PATH_INTELLIGENT = os.path.join(
    "output", "coordinated_multi_market", "tensorboard"
)
MODEL_OUTPUT_PATH_COORDINATED = os.path.join(
    "output", "coordinated_multi_market", "models"
)
SCALER_OUTPUT_PATH_COORDINATED = os.path.join(
    "output", "coordinated_multi_market", "scalers"
)
