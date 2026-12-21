"""FrameStats substate - distribution descriptors for one SPM scan's SP image.

A rich set of descriptors (not just the mean) so heterogeneity / symmetry /
bimodality can be assessed (plan II.6) and the mean-vs-median choice is deferred
to the processing config. `n_pixels` is kept because the dSP uncertainty uses it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class FrameStats(BaseModel):
    """Distribution descriptors of one frame's cropped SP image (pure data)."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    median: float
    std: float
    skewness: Optional[float] = Field(default=None, description="Asymmetry; 0 = symmetric.")
    kurtosis: Optional[float] = Field(default=None, description="Excess kurtosis; 0 = normal tails.")
    minimum: float
    maximum: float
    bimodality: Optional[float] = Field(
        default=None, description="Sarle's BC in (0,1]; > ~0.555 suggests two populations."
    )
    n_pixels: int = Field(..., ge=0)

    @classmethod
    def from_image(cls, img, crop_border: int = 0) -> "FrameStats":
        """Compute all descriptors from an SP image (optionally cropping a border)."""
        from scipy.stats import kurtosis, skew

        a = np.asarray(img, dtype=float)
        if crop_border and a.ndim == 2:
            a = a[crop_border:-crop_border, crop_border:-crop_border]
        x = a[np.isfinite(a)].ravel()
        n = int(x.size)
        if n == 0:
            raise ValueError("FrameStats.from_image: no finite pixels in image")

        g1 = float(skew(x, bias=False)) if n > 2 else None
        g2 = float(kurtosis(x, fisher=True, bias=False)) if n > 3 else None
        bc: Optional[float] = None
        if g1 is not None and g2 is not None and n > 3:
            denom = g2 + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
            bc = float((g1 ** 2 + 1.0) / denom) if denom != 0 else None

        return cls(
            mean=float(np.mean(x)), median=float(np.median(x)), std=float(np.std(x)),
            skewness=g1, kurtosis=g2, minimum=float(x.min()), maximum=float(x.max()),
            bimodality=bc, n_pixels=n,
        )
