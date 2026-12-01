"""
Learning curve figure for a coordinated multi-market training run.

(a) Training: PPO episode reward (rollout/ep_rew_mean from TensorBoard). The episode
    reward is logged before the intraday reward is mixed in (CustomPPO adds it to the
    rollout buffer afterwards), so this panel tracks the day-ahead part only.
(b) Test days: profit of every checkpoint on the held-out test days (04d), split into
    day-ahead position and intraday gain. Optional reference lines from a myopic run
    on the same days: set BESS_MYOPIC_BASELINE to that run's output folder (e.g.
    runs/GB_2025-03-01_2025-03-10/output).

Run selection as in 04c: the latest run unless BESS_MODEL_RUN is set. Without 04d
results only panel (a) is drawn.
"""

import glob
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# repo root on sys.path before plotting_utils, which imports src.shared.config
sys.path.append(str(Path(__file__).resolve().parents[2]))

from plotting_utils import colors, page_height, page_width, set_acm_plot_style
from src.shared.config import (
    BUCKET_SIZE,
    C_RATE,
    CURRENCY_SYMBOL,
    DA_PRICE,
    LOGGING_PATH_COORDINATED,
    MAX_CYCLES_PER_YEAR,
    MIN_TRADES,
    MODEL_OUTPUT_PATH_COORDINATED,
    RI_REWARD_START_STEPS,
    RTE,
    TENSORBOARD_PATH_INTELLIGENT,
)
from src.shared.folder_versioning import selected_run_number

# step at which CustomPPO starts adding rolling intrinsic rewards
RI_REWARD_START = RI_REWARD_START_STEPS


def tensorboard_series(run: str, tag: str) -> pd.Series:
    """Scalar series of a run. 04b's run n writes TensorBoard folder PPO_<n+1>."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = glob.glob(
        os.path.join(TENSORBOARD_PATH_INTELLIGENT, f"PPO_{int(run) + 1}", "*")
    )
    if not files:
        return pd.Series(dtype=float)
    acc = EventAccumulator(files[0])
    acc.Reload()
    if tag not in acc.Tags()["scalars"]:
        return pd.Series(dtype=float)
    events = acc.Scalars(tag)
    return pd.Series([e.value for e in events], index=[e.step for e in events])


def myopic_baseline(output_dir: str, days) -> dict:
    """Total and DA profit of a myopic run on the given days (same accounting)."""
    profit = pd.read_csv(
        glob.glob(
            os.path.join(
                output_dir,
                "myopic_multi_market/rolling_intrinsic_stacked_on_day_ahead_qh",
                f"bs{BUCKET_SIZE}cr{C_RATE}rto{RTE}mc{MAX_CYCLES_PER_YEAR}mt{MIN_TRADES}",
                "profit.csv",
            )
        )[0]
    )
    profit.index = (
        pd.to_datetime(profit["day"], utc=True).dt.tz_convert("Europe/Berlin").dt.date
    )
    da = pd.read_csv(
        glob.glob(os.path.join(output_dir, "myopic_multi_market/day_ahead_milp/*.csv"))[
            0
        ]
    )
    da.index = pd.to_datetime(da["time"], utc=True).dt.tz_convert("Europe/Berlin")
    da_daily = (da["capacity_trade"] * da[DA_PRICE]).groupby(da.index.date).sum()
    return {
        "total": profit["profit"].reindex(days).sum(),
        "da": da_daily.reindex(days).sum(),
        "days": int(profit["profit"].reindex(days).notna().sum()),
    }


if __name__ == "__main__":
    set_acm_plot_style()
    run = selected_run_number(MODEL_OUTPUT_PATH_COORDINATED)
    curve_file = Path(
        LOGGING_PATH_COORDINATED, run, "learning_curve", "learning_curve.csv"
    )
    has_curve = curve_file.exists()
    print(f"Run {run}; checkpoint evaluation {'found' if has_curve else 'not found'}")

    fig, axs = plt.subplots(
        1, 2 if has_curve else 1, figsize=(page_width, page_height / 3.5), squeeze=False
    )
    axs = axs[0]

    # (a) training reward
    reward = tensorboard_series(run, "rollout/ep_rew_mean")
    ax = axs[0]
    ax.plot(reward.index / 1000, reward.values, color="black", alpha=0.25, lw=0.8)
    ax.plot(
        reward.index / 1000,
        reward.rolling(20, min_periods=1).mean().values,
        color="black",
        lw=1.5,
        label="Episode reward (20-rollout mean)",
    )
    ax.axvline(RI_REWARD_START / 1000, color="grey", ls="--", lw=1)
    ax.text(
        RI_REWARD_START / 1000,
        ax.get_ylim()[1],
        " intraday\n rewards on",
        va="top",
        fontsize=7,
        color="grey",
    )
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Mean episode reward")
    ax.set_title("(a) Training reward (day-ahead part)", fontsize=8)
    ax.legend(loc="lower right", frameon=False, fontsize=7)

    # (b) test-day profit per checkpoint
    if has_curve:
        curve = pd.read_csv(curve_file)
        days = sorted(
            pd.to_datetime(
                pd.read_csv(
                    Path(curve_file.parent, curve["checkpoint"].iloc[-1], "profit.csv")
                )["day"],
                utc=True,
            )
            .dt.tz_convert("Europe/Berlin")
            .dt.date
        )
        x = curve["steps"] / 1000
        ax = axs[1]
        # same colours as the stacked profit figures: DA teal, intraday pink
        ax.plot(
            x, curve["total_profit"], marker="o", ms=2.5, color="black", label="Total"
        )
        ax.plot(
            x,
            curve["da_profit"],
            marker="o",
            ms=2.5,
            color=colors["pastel_burgundy"],
            label="Day-ahead position",
        )
        ax.plot(
            x,
            curve["idc_profit"],
            marker="o",
            ms=2.5,
            color=colors["light_blue"],
            label="Intraday gain",
        )
        ax.axvline(RI_REWARD_START / 1000, color="grey", ls="--", lw=1)

        baseline_dir = os.getenv("BESS_MYOPIC_BASELINE")
        if baseline_dir:
            base = myopic_baseline(baseline_dir, days)
            ax.axhline(
                base["total"],
                color="black",
                ls=":",
                lw=1.2,
                label=f"Myopic total ({base['days']} days)",
            )
            ax.axhline(
                base["da"],
                color=colors["pastel_burgundy"],
                ls=":",
                lw=1.2,
                label="Myopic day-ahead",
            )

        ax.set_xlabel("Training steps (thousands)")
        ax.set_ylabel(f"Profit over {len(days)} test days in {CURRENCY_SYMBOL}")
        ax.set_title(
            f"(b) Test days {days[0]:%d %b}-{days[-1]:%d %b %Y}, per checkpoint",
            fontsize=8,
        )
        ax.legend(
            loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=7
        )

    plt.tight_layout()
    plt.savefig(
        "output/figures/learning_curve_Coordinated_Multi_Market.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.savefig(
        "output/figures/learning_curve_Coordinated_Multi_Market.pdf",
        format="pdf",
        bbox_inches="tight",
    )
