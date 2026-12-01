"""
Myopic Multi Market profit and State-of-Charge (SoC) plotting script for ACM e-Energy paper.

Generates:
1. A cumulative profit duration plot for Day-Ahead (DA) and Intraday Continuous (IDC) markets.
2. A State-of-Charge (SoC) comparison plot between DA and IDC strategies.

Requires (written by 02a and 03 for the configured window):
- the day-ahead MILP results (INPUT_DIR_DA)
- the stacked rolling intrinsic run (profit.csv, trades/, vwap/)
"""

import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

import sys
from pathlib import Path

import pandas as pd

# repo root on sys.path before plotting_utils, which imports src.shared.config
sys.path.append(str(Path(__file__).resolve().parents[2]))

from plotting_utils import set_acm_plot_style
from src.shared.config import (
    BUCKET_SIZE,
    C_RATE,
    INPUT_DIR_DA,
    LOGGING_PATH_MYOPIC,
    MAX_CYCLES_PER_YEAR,
    MIN_TRADES,
    RTE,
)
from stacked_profit_plot import plot_stacked_profits

if __name__ == "__main__":
    set_acm_plot_style()

    # same paths as 03_myopic-multi_market.py
    path_idc_base = Path(
        LOGGING_PATH_MYOPIC,
        "rolling_intrinsic_stacked_on_day_ahead_qh",
        f"bs{BUCKET_SIZE}cr{C_RATE}rto{RTE}mc{MAX_CYCLES_PER_YEAR}mt{MIN_TRADES}",
    )

    df_da = pd.read_csv(INPUT_DIR_DA)
    df_da.index = pd.to_datetime(df_da["time"], utc=True).dt.tz_convert("Europe/Berlin")

    plot_stacked_profits(df_da, path_idc_base, "profit_plot_Myopic_Multi_Market")
