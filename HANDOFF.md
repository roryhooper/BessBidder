# Handoff: finish the 60-day coordinated vs myopic comparison locally

Written 2026-12-01 on the HX2 cluster, for continuing on a local machine (macOS). Read
`CLAUDE.md` first for the code structure. It is gitignored, so it comes in the bundle:
copy it to the repo root (step 3). This file covers the current state and the
remaining steps. No data is in git: the trained model, scaler and input files come
from a separate bundle (`bessbidder_handoff_2026-12-01.zip`, see step 3).

## Where things stand

Branch `parallelisation` (based on `gb-market`). GB market, 1 MWh / 1 MW battery.

| Strategy | Window | Status | Result |
|---|---|---|---|
| Myopic (`02a` DA MILP + `03` rolling intrinsic stacked on it) | 2025-01-01 to 2025-03-01, 60 days | Done | Total £6,029.43 (£100.49/day): DA position £4,625.80 + intraday gain £1,403.63. Jan £133/day, Feb £66/day |
| Coordinated (DRL day-ahead + rolling intrinsic), training | Train 2024-03-01 to 2024-12-31 | Done (1.2M steps, 1h37 on 24 cores) | Day-ahead part of the episode reward rose throughout the intraday phase: ~15 at 200-300k steps, ~20 at 500-700k, ~25 at 1.1-1.2M (flattening). Explained variance 0.78 at 200k, 0.87 at the end |
| Coordinated, evaluation (`04c`) | Test 2025-01-01 to 2025-03-01 | **Not done**: HX2 is in maintenance (reservation `upgrade`, 2026-12-01 08:00 to 2026-12-08 08:00). This is what to run locally | - |

Coordinated run settings (run `0` in `runs/GB_2024-03-01_2025-03-03/`):
- `BESS_START=2024-03-01 BESS_END=2025-03-03 BESS_TEST_START=2025-01-01`
- `BESS_TRAINING_STEPS=1200000 BESS_RI_START_STEPS=200000` (200k DA-only warm-up, then 1M steps with intraday rewards)
- `REWARD_SCALE` = 47.23 (GB default in `config.py`): mean daily profit of the standalone rolling intrinsic (`02b`) over the training months Mar-Dec 2024 (306 days). Mar 2024-Feb 2025 gives 50.33, but Jan-Feb 2025 is the test period, so it was not used.
- Seed 42, PPO settings as in the paper (`n_steps=512`, lr 0.003 decaying linearly to 0).

Earlier results, for context only (different windows or settings, not comparable with the above):
- 1-9 Mar 2025, scale 85, 300k steps: coordinated £467.42 vs myopic £598.40. Coordinated took a smaller DA position (£299 vs £485) and gained more intraday (£168 vs £113), but not enough.
- 1-10 Jun 2025: myopic £786.63.

## Things to know

- **Agent days are UTC days.** The feature CSV is UTC-indexed and `prepare_input_data` keys days by UTC date, dropping days with <24 rows or NaN features. With the forecast gap below, the coordinated test set has about 56 of the 60 days. Compare strategies on the days both have.
- **Data gap:** Elexon wind/solar forecasts are missing for 2025-02-09 (UTC). `04a` drops the affected days; the day after also lacks the previous-day spread features. Expect roughly 8-11 Feb missing from the coordinated test. Myopic only needs prices and has all 60 days.
- **Profit accounting** in the stacked figures: the DA position is valued as volume x price (no efficiency loss), so DA + intraday = total. `02a`'s own `charge_costs + discharge_revenues` include losses and are lower. Use the same convention when comparing.
- **`04c` ends with the paper's overfitting check**: it raises `ValueError` if mean train-day profit > 1.1 x test. Winter test vs a year-round training average, or the reverse, trips it for seasonal reasons. Everything is written before the check. `BESS_SKIP_TRAIN_EVAL=1` skips the train-day part entirely.
- `04c` runs the test environment at 100% round-trip efficiency (training uses 86%), as in the paper. This affects the test log's DA profit field, not the stacked intraday results.
- Parallelism: rolling intrinsic days run in a process pool (`src/shared/parallel.py`, one worker per core, `BESS_RI_WORKERS` overrides). Set `OMP_NUM_THREADS=1`.
- EPEX data is licensed: never commit `data/`, `runs/` or `output/` contents, and keep `.env` out of git.

## Steps on the local machine

### 1. Code
The branch was not pushed to GitHub (no credentials on HX2). It is in the bundle as a git
bundle. In an existing clone of the fork (it needs `main` at `a7ca318`):
```bash
unzip -j bessbidder_handoff_2026-12-01.zip bessbidder-parallelisation.bundle -d /tmp
git fetch /tmp/bessbidder-parallelisation.bundle parallelisation:parallelisation
git checkout parallelisation
git push -u origin parallelisation        # optional, from a machine with GitHub access
```

### 2. Environment
- Python 3.12, `pip install -r requirements.txt` (`pulp<3`). Native CBC: `brew install cbc`; PuLP's bundled CBC is x86-only on macOS.
- `.env` in the repo root: `POSTGRES_DB_NAME`, `POSTGRES_DB_HOST`, `POSTGRES_USER` (optional `SQL_PASSWORD`), `EPEX_USER`, `EPEX_PW`, `CBC_PATH=/opt/homebrew/bin/cbc`. Optionally `CBC_TIME_LIMIT=10` (used on HX2).
- PostgreSQL with the database time zone set to Europe/Berlin:
  `ALTER DATABASE <db> SET timezone TO 'Europe/Berlin';` (reconnect afterwards).

### 3. Unpack the bundle (from HX2)
```bash
scp <user>@login.hx2.hpc.ic.ac.uk:~/bessbidder_handoff_2026-12-01.zip .
unzip bessbidder_handoff_2026-12-01.zip -d <repo root>       # paths are relative to the repo root; after step 1
cd <repo root> && shasum -a 256 -c HANDOFF_BUNDLE_SHA256SUMS
ln -s ../../data runs/GB_2024-03-01_2025-03-03/data           # run folders expect data -> ../../data
ln -s ../../data runs/GB_2025-01-01_2025-03-02/data
```
The bundle's `HANDOFF_BUNDLE_README.md` lists every file. It also contains `CLAUDE.md` and
`EPEX_GB_RETRIEVAL.md`, which are gitignored; they unpack into the repo root.

### 4. Check whether the intraday trades are already in the local database
The agent's inputs (forecasts, prices) come from the bundled feature CSV. The database only needs the **GB intraday trades** (table `transactions_intraday_gb`), for:
- test days: delivery 2024-12-31 23:00 UTC to 2025-03-01 23:00 UTC (mostly the 2025 archive; the first hour of 1 Jan is in the 2024 archive)
- train-day evaluation in `04c` (optional): all of Mar-Dec 2024

```sql
SHOW timezone;                                                    -- must be Europe/Berlin
SELECT to_regclass('transactions_intraday_gb');                   -- NULL = table missing
SELECT date_part('year', deliverystart AT TIME ZONE 'UTC') AS year,
       min(deliverystart), max(deliverystart), sum(trade_count) AS trades
FROM transactions_intraday_gb GROUP BY 1 ORDER BY 1;
```
Reference values from HX2 (`sum(trade_count)` = half-hour trades per delivery year, UTC):
- 2024: 23,648,327
- 2025: 32,558,435

If a year is missing or its count differs, (re)load it. This downloads the yearly archive from the EPEX sFTP with your credentials, about 5 minutes per year, and replaces that year:
```bash
python 01d_load_gb_intraday_trades.py 2025          # needed
python 01d_load_gb_intraday_trades.py 2024          # optional: train-day evaluation + first hour of 1 Jan
```

### 5. Run the coordinated evaluation
```bash
cd runs/GB_2024-03-01_2025-03-03
export BESS_START=2024-03-01 BESS_END=2025-03-03 BESS_TEST_START=2025-01-01 \
       BESS_TRAINING_STEPS=1200000 BESS_RI_START_STEPS=200000 \
       OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
# add BESS_SKIP_TRAIN_EVAL=1 if 2024 trades are not loaded
python ../../04c_test_coordinated_multi_market.py
python ../../output/figures/plot_ACMeEnergy_Coordinated_Multi_Market.py
python ../../output/figures/plot_learning_curve_Coordinated_Multi_Market.py
```
Expected: "Evaluating run 0, model model_intelligent_quarterhourly_products", about 56 test days, a few minutes on 8-10 cores. Outputs:
- `output/coordinated_multi_market/logging/0/`: `basic_battery_dam_test_log_v3.csv` and `rolling_intrinsic_intelligently_stacked_on_day_ahead_qh/bs15cr1rto0.86mc365mt10/profit.csv` (+ `trades/`, `vwap/`)
- `output/figures/profit_plot_Coordinated_Multi_Market.png`, `learning_curve_Coordinated_Multi_Market.png`

If `04c` stops with the overfitting `ValueError` after the train days, the results are complete. Just run the plots.

### 6. Compare with myopic on the shared days
Myopic results are in `runs/GB_2025-01-01_2025-03-02/output/` (figure: `figures/profit_plot_Myopic_Multi_Market.png`).
```python
import glob, pandas as pd
P = "bs15cr1rto0.86mc365mt10/profit.csv"
def daily(path):
    d = pd.read_csv(path); d.index = pd.to_datetime(d.day, utc=True).dt.tz_convert("Europe/Berlin").dt.date
    return d.profit
def da(path, price="epex_gb_60min_gbp_per_mwh"):
    d = pd.read_csv(path); d.index = pd.to_datetime(d.time, utc=True).dt.tz_convert("Europe/Berlin")
    return (d.capacity_trade * d[price]).groupby(d.index.date).sum()
M = "runs/GB_2025-01-01_2025-03-02/output/myopic_multi_market/"
C = "runs/GB_2024-03-01_2025-03-03/output/coordinated_multi_market/logging/0/"
out = pd.DataFrame({
    "myopic_total": daily(M + "rolling_intrinsic_stacked_on_day_ahead_qh/" + P),
    "coord_total": daily(C + "rolling_intrinsic_intelligently_stacked_on_day_ahead_qh/" + P),
    "myopic_da": da(M + "day_ahead_milp/11-12.2020_ACM.csv"),
    "coord_da": da(C + "basic_battery_dam_test_log_v3.csv"),
}).dropna(subset=["myopic_total", "coord_total"])
print(len(out), "shared days"); print(out.sum().round(2)); print(out.groupby(pd.to_datetime(out.index).month).sum().round(1))
```

### 7. Optional
- Learning curve per checkpoint (all 121 checkpoints are in the bundle): `python ../../04d_learning_curve_coordinated_multi_market.py`, then the learning-curve plot with `BESS_MYOPIC_BASELINE=<abs path>/runs/GB_2025-01-01_2025-03-02/output`. About 121 x 56 day simulations.
- More seeds, or a longer test window (needs Elexon forecasts after 2025-03-10: run `01c` for the new window).

## HX2 side

- Queued on HX2: evaluation `1859674` (`04c`, same settings) and plot `1859675`. They start automatically when the maintenance ends and write into the HX2 copy of the run folder. If the local evaluation is done, cancel them: `scancel 1859674 1859675`.
- Running on HX2: `sbatch slurm/run.sbatch <steps>` from the repo root (header of `slurm/run.sbatch`). The Slurm scripts (`*.sbatch`, `*.sh`) are gitignored and exist only in the HX2 working copy. Per-job PostgreSQL from `~/pgdata/bessbidder` (`slurm/pg.sh`); jobs refuse to start while that cluster has a running server.
