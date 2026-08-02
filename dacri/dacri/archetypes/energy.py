"""Energy Infrastructure Equipment schema mapping (§7.5) — illustrative."""
from __future__ import annotations


def schema_mapping() -> dict[str, str]:
    """Map the 7 schema dimensions to DOE/EIA-derived fields."""
    return {
        "demand": "field_replacement_demand_from_age_cohort_retirements",
        "supply": "equipment_availability_from_manufacturer_lead_times",
        "inventory": "utility_spare_equipment_counts_where_reported",
        "lifecycle": "refurbishment_yield_from_secondary_market_sources",
        "quality": "equipment_fault_rate_from_reliability_filings",
        "service_risk": "infrastructure_downtime_via_saidi_saifi",
        "criticality": "grid_reliability_impact_tier_from_utility_reported_classification",
    }
