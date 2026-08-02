"""EIA Form 861 / DOE transformer schema coverage (§7.5 illustrative)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dacri.archetypes import energy_mapping


EIA_FORM_861_PAGE = "https://www.eia.gov/electricity/data/eia861/"


def fetch_note() -> str:
    """EIA Form 861 is distributed as multi-sheet XLSX. Manual download recommended."""
    return (
        f"Download annual Form 861 bundle from {EIA_FORM_861_PAGE}. "
        "Expected file: 'Reliability_<YEAR>.xlsx' with SAIDI/SAIFI by utility."
    )


def load_reliability(xlsx_path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx_path, sheet_name=0, header=2)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def schema_coverage(df: pd.DataFrame) -> dict[str, dict]:
    mapping = energy_mapping()
    field_candidates = {
        "demand": ["customers"],
        "supply": [],
        "inventory": [],
        "lifecycle": [],
        "quality": ["saifi", "saidi", "caidi"],
        "service_risk": ["saidi", "saifi"],
        "criticality": ["state"],
    }
    out: dict[str, dict] = {}
    for dim, fields in field_candidates.items():
        present = [c for c in fields if c in df.columns]
        if not present:
            populated = 0.0
        else:
            observed = df.loc[:, present].notna().any(axis=1).to_numpy(dtype=float)
            populated = float(np.mean(observed))
        out[dim] = {
            "mapped_to": mapping[dim],
            "candidate_fields": fields,
            "present_fields": present,
            "populated_fraction": populated,
            "missing_fraction": 1.0 - populated,
        }
    return out


def default_coverage() -> dict[str, dict]:
    """Placeholder coverage statistics when no Form 861 file is available."""
    mapping = energy_mapping()
    base = {
        "demand": 0.30,
        "supply": 0.0,
        "inventory": 0.0,
        "lifecycle": 0.0,
        "quality": 0.95,
        "service_risk": 0.95,
        "criticality": 0.60,
    }
    return {
        dim: {
            "mapped_to": mapping[dim],
            "populated_fraction": p,
            "missing_fraction": 1.0 - p,
        }
        for dim, p in base.items()
    }
