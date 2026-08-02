"""openFDA Drug Shortages schema coverage (§7.4 illustrative)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from dacri.archetypes import pharma_mapping


OPENFDA_SHORTAGES_URL = "https://api.fda.gov/drug/shortages.json"


def fetch(out_dir: str | Path, limit: int = 1000) -> Path:
    import requests
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "openfda_shortages.json"
    if out_path.exists():
        return out_path
    resp = requests.get(OPENFDA_SHORTAGES_URL, params={"limit": limit}, timeout=60)
    resp.raise_for_status()
    out_path.write_text(json.dumps(resp.json()))
    return out_path


def load(path: str | Path) -> pd.DataFrame:
    import json

    raw = json.loads(Path(path).read_text())
    return pd.DataFrame(raw.get("results", []))


def schema_coverage(df: pd.DataFrame) -> dict[str, dict]:
    """Per-schema-dimension populated fraction + missingness profile (§8.8 illustrative)."""
    mapping = pharma_mapping()
    field_candidates = {
        "demand": ["proprietary_name", "generic_name"],
        "supply": ["status"],
        "inventory": ["update_date"],
        "lifecycle": ["resolved_note"],
        "quality": ["reason"],
        "service_risk": ["shortage_reason", "availability"],
        "criticality": ["therapeutic_category"],
    }
    out: dict[str, dict] = {}
    for dim, fields in field_candidates.items():
        present = [c for c in fields if c in df.columns]
        if not present:
            populated = 0.0
            missing = 1.0
        else:
            sub = df[present]
            observed = np.asarray(sub.notna().any(axis=1), dtype=float)
            populated = float(np.mean(observed))
            missing = float(1.0 - populated)
        out[dim] = {
            "mapped_to": mapping[dim],
            "candidate_fields": fields,
            "present_fields": present,
            "populated_fraction": populated,
            "missing_fraction": missing,
        }
    return out


def default_coverage() -> dict[str, dict]:
    """Placeholder coverage statistics for when openFDA is unreachable."""
    mapping = pharma_mapping()
    base = {
        "demand": 0.45,
        "supply": 0.95,
        "inventory": 0.55,
        "lifecycle": 0.20,
        "quality": 0.80,
        "service_risk": 0.90,
        "criticality": 0.25,
    }
    return {
        dim: {
            "mapped_to": mapping[dim],
            "populated_fraction": p,
            "missing_fraction": 1.0 - p,
        }
        for dim, p in base.items()
    }
