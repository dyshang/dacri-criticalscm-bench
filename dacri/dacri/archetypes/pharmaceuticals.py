"""Pharmaceutical schema mapping (§7.4) — illustrative, no full pipeline."""
from __future__ import annotations


def schema_mapping() -> dict[str, str]:
    """Map the 7 schema dimensions to openFDA-derived fields."""
    return {
        "demand": "patient_product_demand_from_prescribing_volume_surrogates",
        "supply": "batch_release_status_from_openfda_status_field",
        "inventory": "distribution_inventory_from_continuous_shortage_duration",
        "lifecycle": "returned_expired_stock_from_recall_feeds",
        "quality": "quality_hold_rate_from_manufacturing_quality_reason_codes",
        "service_risk": "reported_shortage_with_care_impact_severity",
        "criticality": "patient_impact_category_from_clinical_essentiality_registries",
    }
