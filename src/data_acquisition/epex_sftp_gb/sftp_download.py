"""
Download EPEX SPOT Great Britain files from the EPEX market-data sFTP server.

The data is licensed: files are cached under data/ (gitignored) and must never be committed.

Server constraints:
- Credentials EPEX_USER and EPEX_PW come from .env, or from the file named by
  EPEX_CREDENTIALS_FILE in .env (to keep them outside the repository).
- paramiko>=2.9 is required (rsa-sha2-512/256 host keys only).
- The server drops a session after 300 s, so every file gets a fresh connection, is written
  to a ``.part`` file in windows that finish well within that limit, and is only renamed
  once its size matches the remote size. Interrupted downloads resume on the next run.
"""

import logging
import os
import re
from pathlib import Path, PurePosixPath
from typing import List

import paramiko
from dotenv import load_dotenv

load_dotenv()
if os.getenv("EPEX_CREDENTIALS_FILE"):
    load_dotenv(os.path.expanduser(os.environ["EPEX_CREDENTIALS_FILE"]))

SFTP_HOST = "sftp.marketdata.epexspot.com"
SFTP_PORT = 22
SFTP_USERNAME = os.getenv("EPEX_USER")
SFTP_PASSWORD = os.getenv("EPEX_PW")

GB_ROOT = PurePosixPath("/great-britain")
DA_HOURLY_PATH = (
    GB_ROOT / "Day-Ahead Auction" / "Hourly" / "Historical" / "Prices_Volumes"
)
DA_HALF_HOURLY_PATH = (
    GB_ROOT / "Day-Ahead Auction" / "Half-hourly" / "Historical" / "Prices_Volumes"
)
TRANSACTIONS_PATH = (
    GB_ROOT / "Intraday Continuous" / "EOD" / "Historical" / "Transactions"
)

DA_HOURLY_PRICES_RE = re.compile(r"^auction_spot_prices_great-britain_(\d{4})\.csv$")
DA_HALF_HOURLY_PRICES_RE = re.compile(
    r"^hh_auction_spot_prices_great-britain_(\d{4})\.csv$"
)
TRANSACTIONS_RE = re.compile(r"^Continuous_Trades[-_]GB[-_](\d{4})\.zip$")

RAW_DATA_DIR = Path("data", "epex_gb_raw")

# Bytes fetched per connection; small enough to finish inside the 300 s session limit.
RESUME_WINDOW = 128 << 20


def sftp_connect() -> tuple[paramiko.SSHClient, paramiko.SFTPClient]:
    """Open a fresh SSH/SFTP session. The caller must close both."""
    if not SFTP_USERNAME or not SFTP_PASSWORD:
        raise RuntimeError(
            "EPEX_USER and EPEX_PW must be set in .env or EPEX_CREDENTIALS_FILE"
        )
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(
        hostname=SFTP_HOST,
        port=SFTP_PORT,
        username=SFTP_USERNAME,
        password=SFTP_PASSWORD,
        timeout=60,
        banner_timeout=60,
        auth_timeout=60,
        allow_agent=False,
        look_for_keys=False,
    )
    return ssh, ssh.open_sftp()


def _list_remote(remote_dir: PurePosixPath, pattern: re.Pattern) -> dict:
    """Return {year: (file_name, size)} for remote files matching pattern."""
    ssh, sftp = sftp_connect()
    try:
        return {
            int(pattern.match(a.filename).group(1)): (a.filename, a.st_size)
            for a in sftp.listdir_attr(remote_dir.as_posix())
            if pattern.match(a.filename)
        }
    finally:
        sftp.close()
        ssh.close()


def _download_resumable(
    remote_file: PurePosixPath, part: Path, remote_size: int, attempts: int
) -> bool:
    """Append to ``part`` from where it stopped, reconnecting for every window."""
    for attempt in range(1, attempts + 1):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= remote_size:
            return True
        want = min(remote_size - offset, RESUME_WINDOW)
        try:
            ssh, sftp = sftp_connect()
            try:
                with sftp.open(remote_file.as_posix(), "rb") as remote:
                    remote.seek(offset)
                    # prefetch is needed for usable throughput with paramiko
                    remote.prefetch(offset + want)
                    received = 0
                    with open(part, "ab") as local:
                        while received < want:
                            chunk = remote.read(min(1 << 20, want - received))
                            if not chunk:
                                break
                            local.write(chunk)
                            received += len(chunk)
            finally:
                sftp.close()
                ssh.close()
        except Exception as e:  # dropped session: resume from what is on disk
            logging.warning(
                f"Attempt {attempt} for {remote_file.name} dropped "
                f"({part.stat().st_size if part.exists() else 0:,}/{remote_size:,} bytes): {e}"
            )
    return part.exists() and part.stat().st_size >= remote_size


def download_files(
    remote_dir: PurePosixPath,
    pattern: re.Pattern,
    local_dir: Path,
    years: List[int],
    attempts: int = 30,
) -> List[Path]:
    """Download the yearly files in ``remote_dir`` matching ``pattern`` for ``years``.

    Files already on disk with the remote size are skipped.
    """
    local_dir.mkdir(parents=True, exist_ok=True)
    available = _list_remote(remote_dir, pattern)
    local_files = []
    for year in years:
        if year not in available:
            logging.warning(f"No file for {year} in {remote_dir}")
            continue
        name, remote_size = available[year]
        target, part = local_dir / name, local_dir / (name + ".part")
        if target.exists() and target.stat().st_size == remote_size:
            logging.info(f"Cached {name}")
            local_files.append(target)
            continue
        logging.info(f"Downloading {name} ({remote_size / 1e6:.1f} MB)")
        if _download_resumable(remote_dir / name, part, remote_size, attempts):
            part.replace(target)
            local_files.append(target)
        else:
            raise RuntimeError(f"Download of {name} incomplete, re-run to resume")
    return local_files


def download_day_ahead_prices(years: List[int]) -> dict:
    """Download hourly and half-hourly day-ahead auction price files."""
    return {
        "hourly": download_files(
            DA_HOURLY_PATH,
            DA_HOURLY_PRICES_RE,
            RAW_DATA_DIR / "day_ahead_hourly",
            years,
        ),
        "half_hourly": download_files(
            DA_HALF_HOURLY_PATH,
            DA_HALF_HOURLY_PRICES_RE,
            RAW_DATA_DIR / "day_ahead_half_hourly",
            years,
        ),
    }


def download_intraday_transactions(years: List[int]) -> List[Path]:
    """Download the yearly continuous-trade archives."""
    return download_files(
        TRANSACTIONS_PATH,
        TRANSACTIONS_RE,
        RAW_DATA_DIR / "intraday_transactions",
        years,
    )


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    first, last = (
        (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2020, 2023)
    )
    years = list(range(first, last + 1))
    download_day_ahead_prices(years)
    download_intraday_transactions(years)
