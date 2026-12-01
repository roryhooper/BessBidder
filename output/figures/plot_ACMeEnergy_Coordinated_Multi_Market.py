"""
Coordinated multi-market profit and State-of-Charge (SoC) plotting script for ACM e-Energy paper.

This script:
1. A cumulative profit duration plot for Day-Ahead (DA) and Intraday Continuous (IDC) markets.
2. A State-of-Charge (SoC) comparison plot between DA and IDC strategies.

Requires (written by 04c for the evaluated run, the latest one unless BESS_MODEL_RUN
is set):
- the DRL day-ahead test log (TEST_CSV_NAME)
- the rolling intrinsic run stacked on it (profit.csv, trades/, vwap/)
"""

import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

import os
import sys
from pathlib import Path

import pandas as pd

# repo root on sys.path before plotting_utils, which imports src.shared.config
sys.path.append(str(Path(__file__).resolve().parents[2]))

from plotting_utils import set_acm_plot_style
from src.shared.config import (
    BUCKET_SIZE,
    C_RATE,
    LOGGING_PATH_COORDINATED,
    MAX_CYCLES_PER_YEAR,
    MIN_TRADES,
    RTE,
    TEST_CSV_NAME,
)
from src.shared.evaluate_rl_model import load_data
from src.shared.folder_versioning import selected_run_number
from stacked_profit_plot import plot_stacked_profits

if __name__ == "__main__":
    set_acm_plot_style()

    # same paths as 04c_test_coordinated_multi_market.py
    run_path = Path(
        LOGGING_PATH_COORDINATED, selected_run_number(LOGGING_PATH_COORDINATED)
    )
    path_idc_base = Path(
        run_path,
        "rolling_intrinsic_intelligently_stacked_on_day_ahead_qh",
        f"bs{BUCKET_SIZE}cr{C_RATE}rto{RTE}mc{MAX_CYCLES_PER_YEAR}mt{MIN_TRADES}",
    )
    print(f"Plotting coordinated run {run_path}")

    df_da = load_data(os.path.join(run_path, TEST_CSV_NAME))
    df_da.index = pd.to_datetime(df_da.index, utc=True).tz_convert("Europe/Berlin")
    # the environment logs the state of charge as an observation (0-1)
    df_da = df_da.rename(columns={"obs: soc_t": "soc"})

    plot_stacked_profits(df_da, path_idc_base, "profit_plot_Coordinated_Multi_Market")
