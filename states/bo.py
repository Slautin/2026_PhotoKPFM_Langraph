"""BO substate - the GP iteration snapshot attached to a bo step.

Freezes the LIVE posterior at that iteration (plan Section III.2): prediction +
uncertainty over the whole grid, the acquisition values, and the well chosen
next. Capturing the live prediction is what lets us reconstruct the run exactly.
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from utils.arrays import NDArrayF


class BO(BaseModel):
    """One Bayesian-optimization iteration snapshot (pure data)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    hyperparams: dict[str, Any] = Field(
        default_factory=dict,
        description="Posterior-weighted GP hyperparameters (lengthscale, scale, noise fraction).",
    )
    mean: NDArrayF = Field(..., description="GP posterior mean delta-SP over the full X_gp grid.")
    var: NDArrayF = Field(..., description="GP latent variance over the grid (latent_sd**2).")
    acq: NDArrayF = Field(..., description="Acquisition values over the grid (= latent_sd for MU).")
    new_measurement_sd: Optional[NDArrayF] = Field(
        default=None, description="Predictive SD incl. observation noise, over the grid."
    )
    next_idx: int = Field(..., description="Well selected for the next step.")
    measured_idx: list[int] = Field(default_factory=list)
    available_idx: list[int] = Field(default_factory=list)
