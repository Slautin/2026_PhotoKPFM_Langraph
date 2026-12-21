"""Acquisition substate (block 4) - seeds, cadence, budget, rule (pure config).

The selection algorithm lives in utils.gp.select_next (policy, called by a node);
this block only holds its parameters.
"""
from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field

# A seed is EITHER a well index (int) OR a composition {component: percent}.
SeedSpec = Union[int, dict[str, float]]


class Acquisition(BaseModel):
    """State block 4 - acquisition settings (data only)."""

    model_config = ConfigDict(extra="forbid")

    seeds: list[SeedSpec] = Field(
        ..., min_length=1,
        description="Seed wells: composition dicts like {FA: 100} (missing components = 0), "
                    "or raw well indices. Resolved to indices at setup.",
    )
    n_steps: int = Field(..., ge=1, description="BO steps after the seeds (10-15).")
    ref_interval: int = Field(default=3, ge=1, description="HOPG reference every N sample wells.")
    allow_resampling: bool = Field(
        default=False, description="If False, a well is never measured twice (plan II.5)."
    )
    acq_type: Literal["MU"] = Field(
        default="MU", description="Acquisition rule; MU = max latent uncertainty (argmax latent SD)."
    )
