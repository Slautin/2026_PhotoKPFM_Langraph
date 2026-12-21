"""Geometry substate (block 2b) - the stage / physical space.

Where each library well physically sits in stage coordinates, plus the height
calibration used on approach. Linked to composition only by well index.

Relationship:
    coord_array (sample frame) + rep_points at rep_idx (measured stage anchors)
        --affine--> centers_stage (stage frame)   <- probe is driven here
    height_cal rows [x, y, height] --plane fit--> sample height at any (x, y)
    HOPG lives at its own hopg_coords, separate from the library.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from utils.arrays import NDArrayF


class Geometry(BaseModel):
    """State block 2b - geometry (stage space; partly measured, partly derived)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    coord_array: NDArrayF = Field(..., description="Plate layout in the sample frame, shape (n_wells, 2).")
    rep_points: NDArrayF = Field(
        ..., description="Measured stage positions of reference ('reper') corners, shape (N, 2), N>=2."
    )
    rep_idx: Optional[list[int]] = Field(
        default=None, description="Well index each rep_points row corresponds to (len == N)."
    )
    centers_stage: Optional[NDArrayF] = Field(
        default=None, description="Well centers in stage coords (n_wells, 2); derived from the affine."
    )
    hopg_coords: Optional[NDArrayF] = Field(
        default=None, description="HOPG reference stage position(s), shape (2,) or (n_hopg, 2)."
    )
    height_cal: Optional[NDArrayF] = Field(
        default=None, description="Height-calibration points (M, 3) columns [x, y, height]."
    )

    @model_validator(mode="after")
    def _check_shapes(self) -> "Geometry":
        ca = self.coord_array
        if ca.ndim != 2 or ca.shape[1] != 2:
            raise ValueError(f"coord_array must be (n_wells, 2), got {ca.shape}")
        rp = self.rep_points
        if rp.ndim != 2 or rp.shape[1] != 2 or rp.shape[0] < 2:
            raise ValueError(f"rep_points must be (N>=2, 2), got {rp.shape}")
        if self.rep_idx is not None and len(self.rep_idx) != rp.shape[0]:
            raise ValueError(f"rep_idx length {len(self.rep_idx)} != rep_points count {rp.shape[0]}")
        if self.centers_stage is not None:
            cs = self.centers_stage
            if cs.ndim != 2 or cs.shape[1] != 2:
                raise ValueError(f"centers_stage must be (n_wells, 2), got {cs.shape}")
            if cs.shape[0] != ca.shape[0]:
                raise ValueError(f"centers_stage has {cs.shape[0]} wells but coord_array has {ca.shape[0]}")
        if self.hopg_coords is not None:
            hc = self.hopg_coords
            if not ((hc.ndim == 1 and hc.shape[0] == 2) or (hc.ndim == 2 and hc.shape[1] == 2)):
                raise ValueError(f"hopg_coords must be (2,) or (n_hopg, 2), got {hc.shape}")
        if self.height_cal is not None:
            if self.height_cal.ndim != 2 or self.height_cal.shape[1] != 3:
                raise ValueError(f"height_cal must be (M, 3), got {self.height_cal.shape}")
        return self
