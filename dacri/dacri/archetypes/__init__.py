"""Per-archetype DAG builders and schema mappings (§7.1–§7.5)."""

from .digital_infra import build_dag as build_di
from .semiconductors import build_dag as build_se
from .critical_materials import build_dag as build_cm
from .pharmaceuticals import schema_mapping as pharma_mapping
from .energy import schema_mapping as energy_mapping

__all__ = [
    "build_di",
    "build_se",
    "build_cm",
    "pharma_mapping",
    "energy_mapping",
]
