"""
Learning curve of the coordinated multi-market strategy.

Evaluates every checkpoint saved by 04b (every 10k steps, plus the final model) on the
held-out test days, exactly as 04c evaluates the final model: the agent places
day-ahead bids, then the rolling intrinsic is stacked on them. All checkpoint-day
rolling intrinsic runs go to the worker pool at once (src/shared/parallel.py).

Writes, under logging/<run>/learning_curve/:
- <checkpoint>/: test log, profit.csv, trades/ and vwap/ (same layout as 04c)
- learning_curve.csv: steps, checkpoint, days, DA, IDC and total profit

Run selection as in 04c: the latest run unless BESS_MODEL_RUN is set.
Plot with output/figures/plot_learning_curve_Coordinated_Multi_Market.py.
"""

import os
import re
import shutil
from pathlib import Path

import pandas as pd
from loguru import logger
from stable_baselines3.common.vec_env import DummyVecEnv

from src.coordinated_multi_market.basic_battery_dam_env import BasicBatteryDAM
from src.coordinated_multi_market.custom_ppo import CustomPPO
from src.coordinated_multi_market.learning_utils import (
    agent_dates,
    load_input_data,
    prepare_input_data,
)
from src.coordinated_multi_market.rolling_intrinsic.testing_rolling_intrinsic_qh_intelligent_stacking import (
    _select_days,
    _simulate_stacked_day,
    _write_profits,
)
from src.shared.config import (
    BUCKET_SIZE,
    C_RATE,
    COORDINATED_MODEL_NAME_QH,
    DA_PRICE,
    LOGGING_PATH_COORDINATED,
    MAX_CYCLES_PER_YEAR,
    MIN_TRADES,
    MODEL_OUTPUT_PATH_COORDINATED,
    RTE,
    SCALER_OUTPUT_PATH_COORDINATED,
    TEST_CSV_NAME,
)
from src.shared.folder_versioning import selected_run_number
from src.shared.parallel import get_ri_executor, ri_workers

CHECKPOINT_RE = re.compile(r"^ppo_stacked_checkpoint_(\d+)_steps\.zip$")


def list_checkpoints(model_dir: str) -> list[tuple[int, str]]:
    """(training steps, model file name without .zip), in training order.

    The final model is saved after the last rollout; it is placed after the last
    checkpoint (its exact step count is not stored in the file name).
    """
    found = sorted(
        (int(m.group(1)), name[: -len(".zip")])
        for name in os.listdir(model_dir)
        if (m := CHECKPOINT_RE.match(name))
    )
    if os.path.exists(os.path.join(model_dir, COORDINATED_MODEL_NAME_QH + ".zip")):
        last = found[-1][0] if found else 0
        found.append((last + 1, COORDINATED_MODEL_NAME_QH))
    return found


def run_agent(model_file: str, input_data: dict, log_dir: Path) -> pd.DataFrame:
    """Day-ahead bids of one model on the test days (as in 04c); returns its test log."""
    model = CustomPPO.load(path=model_file)
    for key, value in input_data.items():
        env = BasicBatteryDAM(
            modus="test", logging_path=str(log_dir), input_data={key: value}
        )
        env = DummyVecEnv([lambda: env])
        obs = env.reset()
        for _ in range(24):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            if done:
                break
        env.close()
    log = pd.read_csv(log_dir / TEST_CSV_NAME, index_col="time", parse_dates=True)
    log.index = log.index.tz_convert("Europe/Berlin")
    return log


if __name__ == "__main__":
    run = selected_run_number(MODEL_OUTPUT_PATH_COORDINATED)
    model_dir = os.path.join(MODEL_OUTPUT_PATH_COORDINATED, run)
    scaler_dir = os.path.join(SCALER_OUTPUT_PATH_COORDINATED, run)
    out_base = Path(LOGGING_PATH_COORDINATED, run, "learning_curve")

    checkpoints = list_checkpoints(model_dir)
    logger.info(f"Run {run}: {len(checkpoints)} checkpoints, {ri_workers()} workers")

    _, df_test = load_input_data(write_test=False)
    input_data_test = prepare_input_data(df_test, scaler_dir, fit_scaler=False)
    days = _select_days(agent_dates(df_test, input_data_test))
    day_keys = [d.replace(hour=0, minute=0, second=0, microsecond=0) for d in days]
    logger.info(f"Test days: {[d.date().isoformat() for d in day_keys]}")

    executor = get_ri_executor()
    futures, da_profit = {}, {}
    for steps, name in checkpoints:
        ckpt_dir = out_base / name
        shutil.rmtree(ckpt_dir, ignore_errors=True)  # the test log is appended to
        (ckpt_dir / "trades").mkdir(parents=True)
        (ckpt_dir / "vwap").mkdir()

        drl_output = run_agent(
            os.path.join(model_dir, name + ".zip"), input_data_test, ckpt_dir
        )
        # DA valued as the stacked profit.csv books it (volume x price), as in the plots
        daily = (
            (drl_output["capacity_trade"] * drl_output[DA_PRICE])
            .groupby(drl_output.index.date)
            .sum()
        )
        da_profit[name] = sum(daily.get(d.date(), 0.0) for d in day_keys)

        for day, key in zip(days, day_keys):
            future = executor.submit(
                _simulate_stacked_day,
                day,
                drl_output,
                str(ckpt_dir / "trades"),
                str(ckpt_dir / "vwap"),
                0,
                BUCKET_SIZE,
                C_RATE,
                RTE,
                MAX_CYCLES_PER_YEAR,
                MIN_TRADES,
            )
            futures[future] = (name, key)
        logger.info(
            f"Agent done for {name} ({steps} steps), rolling intrinsic submitted"
        )

    results = {name: {} for _, name in checkpoints}
    for i, (future, (name, key)) in enumerate(futures.items(), 1):
        results[name][key] = future.result()
        if i % 50 == 0 or i == len(futures):
            logger.info(f"{i}/{len(futures)} checkpoint-days simulated")

    rows = []
    for steps, name in checkpoints:
        _write_profits(out_base / name / "profit.csv", results[name])
        total = sum(profit for profit, _ in results[name].values())
        rows.append(
            {
                "steps": steps,
                "checkpoint": name,
                "days": len(results[name]),
                "da_profit": da_profit[name],
                "idc_profit": total - da_profit[name],
                "total_profit": total,
            }
        )
    curve = pd.DataFrame(rows)
    curve.to_csv(out_base / "learning_curve.csv", index=False)
    logger.info("Learning curve:\n" + curve.round(2).to_string(index=False))
