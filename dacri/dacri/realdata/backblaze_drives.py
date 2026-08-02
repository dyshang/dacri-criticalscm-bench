"""Drive-level SMART feature loader for the Plan B-lite §8.9 sanity check."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm


# Per §8.9: seven SMART columns plus power-on hours as an age proxy.
DEFAULT_SMART_FEATURES = [
    "smart_5_raw",      # reallocated sectors
    "smart_9_raw",      # power-on hours (age proxy)
    "smart_187_raw",    # reported uncorrectable errors
    "smart_188_raw",    # command timeout
    "smart_194_raw",    # temperature
    "smart_197_raw",    # current pending sector count
    "smart_198_raw",    # offline uncorrectable sector count
]


def load_drive_level(
    quarter_dir: str | Path,
    features: list[str] | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Load all daily CSVs in a Backblaze quarter and concat at drive-day granularity.

    Returns a long DataFrame indexed by (serial_number, date) with columns:
    date, serial_number, model, capacity_bytes, failure, *features.
    """
    features = list(features or DEFAULT_SMART_FEATURES)
    base_cols = ["date", "serial_number", "model", "capacity_bytes", "failure"]
    csv_files = sorted(Path(quarter_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"no CSV files in {quarter_dir}")

    frames = []
    it = tqdm(csv_files, desc="loading backblaze") if show_progress else csv_files
    for f in it:
        wanted = base_cols + features
        try:
            df = pd.read_csv(f, usecols=lambda c, wanted=wanted: c in wanted)
        except ValueError:
            df = pd.read_csv(f)
            df = df[[c for c in wanted if c in df.columns]]
        frames.append(df)
    big = pd.concat(frames, ignore_index=True)
    big["date"] = pd.to_datetime(big["date"])
    big["failure"] = big["failure"].fillna(0).astype(int)
    return big.sort_values(["serial_number", "date"]).reset_index(drop=True)


def split_failed_and_clean(df: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Partition serials into failed (serial -> last date) and clean (no failure)."""
    fail_rows = df.loc[df["failure"] == 1, ["serial_number", "date"]]
    fail_rows = fail_rows.drop_duplicates(subset="serial_number", keep="last")
    failed_map = fail_rows.set_index("serial_number")["date"]
    all_serials = df["serial_number"].unique()
    clean_serials = [s for s in all_serials if s not in failed_map.index]
    return failed_map, clean_serials
