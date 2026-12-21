"""Processing substate - how a dark/light scan pair becomes one delta-SP (pure config)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Processing(BaseModel):
    """State block 5 - delta-SP definition (data only)."""

    model_config = ConfigDict(extra="forbid")

    statistic: Literal["mean", "median"] = Field(
        default="mean", description="Center of the per-pixel SPV map -> delta-SP value."
    )
    error: Literal["spatial_std", "spatial_iqr"] = Field(
        default="spatial_std", description="Spread of the SPV map -> reported error (s_spatial)."
    )
    crop_border: int = Field(default=10, ge=0, description="Pixels trimmed from each edge.")
    align: Literal["topography", "none"] = Field(
        default="topography", description="Register dark/light via topography before subtracting."
    )
