"""AFM / KPFM instrument settings (block 6) - nominal run configuration.

Defaults for the run (from YAML); what was ACTUALLY used per scan lives in
ScanParams. Scan geometry can also be read from the instrument in one request.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Probe(BaseModel):
    """Cantilever / tip information (plan III.1); all optional."""

    model_config = ConfigDict(extra="forbid")

    model: Optional[str] = None
    coating: Optional[str] = Field(default=None, description="Conductive coating for KPFM, e.g. PtIr.")
    sensitivity_nm_v: Optional[float] = None
    spring_constant_n_m: Optional[float] = None
    resonance_khz: Optional[float] = None


class AFM(BaseModel):
    """State block 6 - nominal AFM/KPFM settings (pure config)."""

    model_config = ConfigDict(extra="forbid")

    # --- illumination (photo-KPFM core) ---
    illumination: float = Field(..., ge=0, description="Light level for the illuminated scan (0-100).")
    illumination_delay_s: float = Field(
        default=20.0, ge=0,
        description="Wait after switching the light ON before the light scan; applied by the measure node.",
    )

    # --- KPFM mode / feedback (concern #4) ---
    kpfm_mode: Literal["AM_single", "AM_dual", "FM_single", "FM_dual"] = Field(default="AM_dual")
    grounding: Optional[str] = Field(default=None, description="Sample grounding (logged for concern #4).")
    nap_tip_voltage_v: float = Field(default=3.0, description="KPFM drive / nap tip voltage.")
    lift_height_m: Optional[float] = Field(default=None, description="Lift height for dual-pass KPFM.")
    trigger_point: Optional[float] = Field(default=None, description="KPFM trigger point.")

    # --- scan geometry (cheap: one instrument read) ---
    scan_size_m: float = Field(..., gt=0)
    scan_pixels: int = Field(..., gt=0)
    scan_rate_hz: float = Field(default=1.0, gt=0)
    scan_angle_deg: float = Field(default=0.0)

    # --- approach / motion ---
    setpoint_ratio: float = Field(..., gt=0, description="AC setpoint ratio for approach.")
    withdraw_m: float = Field(default=500e-6, ge=0, description="Retract distance between wells.")

    # --- probe + escape hatch ---
    probe: Optional[Probe] = None
    extra: dict[str, Any] = Field(
        default_factory=dict, description="Any other instrument settings not enumerated above."
    )
