"""Composition substate (block 2a) - the model space.

Fixed the moment the library is synthesized; never changes during a run.
This is what the GP regresses delta-SP on.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from utils.arrays import NDArrayF


class Composition(BaseModel):
    """State block 2a - composition (immutable model space)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    lib_type: Literal["binary", "ternary"] = Field(
        ..., description="Library type / dimensionality."
    )
    components: list[str] = Field(
        ..., min_length=1,
        description="Component names, in composition_map column order (e.g. [FA, BDA, PEA]).",
    )
    composition_map: NDArrayF = Field(
        ...,
        description=(
            "Raw composition per well, shape (n_wells, n_components). "
            "Ternary -> (n, 3) PEA/BDA/FA fractions; binary -> (n, 1) or (n, 2)."
        ),
    )
    X_gp: NDArrayF = Field(
        ...,
        description=(
            "GP input derived from composition, shape (n_wells, d). "
            "d=1 for the binary axis; d=2 for ternary barycentric->cartesian."
        ),
    )

    @model_validator(mode="after")
    def _check_shapes(self) -> "Composition":
        n_comp = self.composition_map.shape[0]
        n_x = self.X_gp.shape[0]
        if n_comp != n_x:
            raise ValueError(
                f"well-count mismatch: composition_map has {n_comp} wells but X_gp has {n_x}"
            )
        if len(self.components) != self.composition_map.shape[1]:
            raise ValueError(
                f"components length {len(self.components)} != composition_map columns "
                f"{self.composition_map.shape[1]}"
            )
        return self
