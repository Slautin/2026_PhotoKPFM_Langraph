"""Instrument boundary: the only operations that touch the microscope.

Two implementations - emulator (replay .h5) and hardware (aespm) - satisfy this
Protocol, so live and emulator runs are the SAME graph. Operations raise on
failure; the measure node catches it -> Step.status='failed' -> retry edge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Protocol, runtime_checkable

import numpy as np

from states.afm import AFM
from states.geometry import Geometry


@dataclass
class RawScan:
    """One acquired scan, straight from the instrument (or replay).

    Transient carrier for the raw arrays, which the Scan state model does not
    hold: the measure node uses sp/topo for FrameStats + compute_dsp, writes them
    to disk, then builds the lightweight Scan (path + stats, no arrays).
    """

    sp: np.ndarray                 # surface-potential channel (2D)
    topo: Optional[np.ndarray]     # topography channel (2D); None when unavailable (emulator)
    filename: str                  # source .ibw file name
    metadata: dict                 # raw header


@runtime_checkable
class InstrumentOps(Protocol):
    """The instrument boundary, injected into the measure/preflight nodes."""

    def move_and_approach(self, well_idx: int, afm: AFM, geometry: Optional[Geometry]) -> None:
        """Drive to well `well_idx` and leave the tip settled & ready to scan.

        Hardware: resolve stage xy = geometry.centers_stage[well_idx] and the sample
                  height from geometry.height_cal (plane fit), then move/approach/tune.
        Emulator: no stage - just record well_idx for the frame lookup.
        Raises on positioning/approach failure (or no data for the well, in emulation).
        """

    def acquire_scan(self, condition: Literal["dark", "light"], afm: AFM) -> RawScan:
        """Acquire one frame for the condition and read it back.

        Sets illumination (0 for dark; afm.illumination + illumination_delay_s for light),
        scans, returns SP + topography + metadata. Raises on scan timeout.
        """

    def acquire_reference(self, afm: AFM, geometry: Optional[Geometry]) -> RawScan:
        """Move to the HOPG reference and acquire ONE dark scan (HOPG doesn't react to light).

        Hardware: drive to geometry.hopg_coords, approach, scan dark.
        Emulator: return a synthetic flat dark frame (emulation placeholder).
        Logged for offline Fermi-level calibration; never fed to the GP.
        """

    def read_stage_position(self) -> np.ndarray:
        """Current stage (x, y). Used for reper-corner registration in preflight."""
