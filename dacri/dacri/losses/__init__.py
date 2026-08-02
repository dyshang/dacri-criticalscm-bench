"""Archetype-specific loss functions L_e (§7.1–§7.3)."""

from .digital_infra import DILoss
from .semiconductors import SELoss
from .critical_materials import CMLoss

__all__ = ["DILoss", "SELoss", "CMLoss"]
