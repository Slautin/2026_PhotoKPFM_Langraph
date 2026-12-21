"""Well substate - one library-well measurement: dark + light + ΔSP.

ΔSP sign convention: value = stat(light) - stat(dark) (surface photovoltage).
The sign is applied in the node; this model just records value, uncertainty and
which statistic was used.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from states.scan import Scan


class DSP(BaseModel):
    """The ΔSP result for a well (pure data)."""

    model_config = ConfigDict(extra="forbid")

    value: float = Field(..., description="ΔSP = stat(light) - stat(dark).")
    sigma: float = Field(
        ..., ge=0, description="Uncertainty; propagated standard error (lower bound, upgradeable)."
    )
    statistic: Literal["mean", "median"] = Field(..., description="Frame statistic used for value.")


class Well(BaseModel):
    """One well measurement = dark scan + light scan + ΔSP (pure data)."""

    model_config = ConfigDict(extra="forbid")

    well_idx: int = Field(..., ge=0, description="Index of the measured well in the library.")
    composition: Optional[list[float]] = Field(
        default=None, description="Composition of the well (derivable from well_idx)."
    )
    dark: Scan
    light: Scan
    dsp: DSP
