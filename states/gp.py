"""GP configuration substate (block 3) for the marginalized photo-KPFM GP.

The model (utils/gp.py) marginalizes over (lengthscale, signal scale, noise
fraction) by quadrature, so these are PRIOR DISTRIBUTIONS, not point values.
Priors are data here; utils.gp.build_prior_grid turns them into quadrature nodes.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Prior(BaseModel):
    """A 1-D prior for one GP hyperparameter (the YAML dist-spec)."""

    model_config = ConfigDict(extra="forbid")

    dist: Literal["lognormal", "beta"]
    # lognormal: nodes = center * exp(log_sd * z)   (Gauss-Hermite)
    center: Optional[float] = Field(default=None, gt=0)
    log_sd: Optional[float] = Field(default=None, gt=0)
    # beta on [0, 1]:                                (Gauss-Jacobi)
    alpha: Optional[float] = Field(default=None, gt=0)
    beta: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check(self) -> "Prior":
        if self.dist == "lognormal" and (self.center is None or self.log_sd is None):
            raise ValueError("lognormal prior needs center and log_sd")
        if self.dist == "beta" and (self.alpha is None or self.beta is None):
            raise ValueError("beta prior needs alpha and beta")
        return self


class GPConfig(BaseModel):
    """State block 3 - marginalized GP configuration (pure data)."""

    model_config = ConfigDict(extra="forbid")

    nu: Literal[0.5, 1.5, 2.5] = Field(default=1.5, description="Matern smoothness.")
    order: int = Field(default=13, ge=3, description="Quadrature order per hyperparameter.")
    seed_scale_mV: Optional[float] = Field(
        default=None, gt=0, description="Fixed y-scale (mV); None = SD of the seed responses."
    )
    baseline_offset_sd_mV: float = Field(
        default=1000.0, gt=0, description="Prior SD of the marginalized constant offset (mV)."
    )
    lengthscale: Prior = Field(
        default_factory=lambda: Prior(dist="lognormal", center=0.30, log_sd=0.70),
        description="Prior on the isotropic lengthscale (normalized coords).",
    )
    signal_scale: Prior = Field(
        default_factory=lambda: Prior(dist="lognormal", center=1.0, log_sd=0.70),
        description="Prior on the total response scale.",
    )
    noise_fraction: Prior = Field(
        default_factory=lambda: Prior(dist="beta", alpha=2.0, beta=2.0),
        description="Prior on rho = noise / total variance, in [0, 1].",
    )
