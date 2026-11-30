import os

from dotenv import load_dotenv
from pulp import COIN_CMD, PULP_CBC_CMD

load_dotenv()

# PuLP's bundled CBC binary is x86-only on macOS. Set CBC_PATH in .env (e.g.
# /opt/homebrew/bin/cbc) to use a native CBC build instead; otherwise the bundled
# solver is used as before.
CBC_PATH = os.getenv("CBC_PATH")

# Optional time limit (seconds) per rolling intrinsic MILP. The big-M formulation has a
# weak relaxation and CBC can fail to close the gap on some instances (bound > 0 while
# the best solution is "no trade"). With a limit, the best solution found is used.
CBC_TIME_LIMIT = float(os.getenv("CBC_TIME_LIMIT")) if os.getenv("CBC_TIME_LIMIT") else None


def cbc_solver(msg: int = 0):
    """CBC solver for the rolling intrinsic optimisation."""
    if CBC_PATH:
        return COIN_CMD(path=CBC_PATH, msg=msg, timeLimit=CBC_TIME_LIMIT)
    return PULP_CBC_CMD(msg=msg, timeLimit=CBC_TIME_LIMIT)
