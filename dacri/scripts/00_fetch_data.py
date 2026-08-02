"""Fetch all public datasets needed for §7 calibration and §8.9 sanity check.

Run from the repo root:
    PYTHONPATH=. python scripts/00_fetch_data.py --year 2024 --quarter 1

What this downloads:
  - Backblaze drive stats (one quarter)   -> data/raw/backblaze/data_Q{q}_{year}/
  - SECOM (UCI)                            -> data/raw/secom/
  - openFDA drug shortages (1k records)    -> data/raw/openfda/
  - USGS MCS cobalt:  manual (see notes)   -> data/raw/usgs/cobalt_annual.csv
  - EIA Form 861:     manual (see notes)   -> data/raw/eia/Reliability_{year}.xlsx

USGS MCS 2025 is distributed as PDFs. The default calibration in
dacri/calibration/usgs.py already ships a hand-extracted fallback for cobalt
2020-2024, sufficient for development. Replace with real CSV when convenient.

EIA Form 861 is multi-sheet XLSX bundled in an annual ZIP. Manual download
recommended because the URL is republished each year.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dacri.calibration import backblaze, secom, openfda


def _safe(label: str, fn, *args, **kwargs) -> None:
    print(f"[{label}] fetching ...")
    try:
        result = fn(*args, **kwargs)
        print(f"[{label}] OK -> {result}")
    except Exception as e:
        print(f"[{label}] FAILED: {type(e).__name__}: {e}")
        print(f"[{label}] you can still develop with default_calibration() in the corresponding module")


def main(year: int, quarter: int, data_root: str) -> None:
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    _safe("backblaze", backblaze.fetch, root / "backblaze", year=year, quarter=quarter)
    _safe("secom", secom.fetch, root / "secom")
    _safe("openfda", openfda.fetch, root / "openfda", limit=1000)

    print()
    print("[usgs]    MANUAL: download MCS 2025 cobalt PDF and extract annual table to")
    print(f"          {root / 'usgs' / 'cobalt_annual.csv'}")
    print("          schema: year, world_mine_production_kt, us_apparent_consumption_kt,")
    print("                  us_net_import_reliance_pct, us_stocks_kt, us_recycling_share_pct,")
    print("                  price_usd_per_kg")
    print("          (a fallback for 2020-2024 is hard-coded in dacri/calibration/usgs.py)")
    print()
    print("[eia]     MANUAL: download EIA Form 861 reliability XLSX to")
    print(f"          {root / 'eia' / 'Reliability_<YEAR>.xlsx'}")
    print("          from https://www.eia.gov/electricity/data/eia861/")
    print()
    print("Done. Run `python scripts/01_build_archetypes.py` next.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--quarter", type=int, default=1)
    parser.add_argument("--data-root", default="data/raw")
    args = parser.parse_args()
    main(args.year, args.quarter, args.data_root)
