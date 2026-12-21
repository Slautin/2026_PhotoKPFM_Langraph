"""ScanParams substate - the curated acquisition settings for one scan.

Distinct from the raw ibw `metadata`: these are the knobs we set deliberately.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ScanParams(BaseModel):
    """Acquisition settings for one scan (pure data)."""

    model_config = ConfigDict(extra="forbid")

    illumination: float = Field(..., ge=0, description="Illumination level (0 = dark).")
    scan_direction: Optional[Literal["up", "down"]] = Field(
        default=None, description="Scan direction (dark vs light pass)."
    )
    dz: Optional[float] = Field(default=None, description="Lift / nap height, m.")
    setpoint: Optional[float] = Field(default=None, description="AC setpoint used for approach.")
    trigger_point: Optional[float] = Field(default=None, description="KPFM trigger point.")
    scan_rate: Optional[float] = Field(default=None, description="Scan rate, Hz.")
    wait_between: Optional[float] = Field(
        default=None, description="Settle time after illumination change, s."
    )
    other: dict[str, Any] = Field(default_factory=dict, description="Any other instrument settings.")
