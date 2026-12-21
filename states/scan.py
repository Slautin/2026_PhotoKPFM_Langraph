"""Scan substate - one acquisition (dark or light), by file reference.

The 2D pixels are NOT kept in state; `path` references the .ibw file and `stats`
holds the descriptors we actually use. Pixels are reloaded from `path` on demand.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from states.frame_stats import FrameStats
from states.scan_params import ScanParams


class Scan(BaseModel):
    """One SPM scan (pure data; pixels live on disk)."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., description="Reference to the .ibw file (source of pixels + metadata).")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Parsed ibw header (cached).")
    stats: FrameStats
    params: ScanParams
    timestamp: Optional[datetime] = Field(default=None, description="Acquisition time of this frame.")
    status: Literal["ok", "failed", "skipped"] = "ok"
