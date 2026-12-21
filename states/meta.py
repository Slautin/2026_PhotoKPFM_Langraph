"""Run metadata & provenance substate (plan Section III.1).

Captures the identifying and reproducibility information for a single
photoKPFM experimental run, so the run can be fully reconstructed later.
"""
from __future__ import annotations

import importlib.metadata as _md

from pydantic import BaseModel, ConfigDict, Field

# Libraries whose versions we record for provenance / reconstruction.
_TRACKED_LIBS: list[str] = [
    "torch", "gpytorch", "botorch", "numpy", "scipy",
    "matplotlib", "h5py", "imageio", "pillow",
    "langgraph", "langchain-core", "pydantic", "aespm", "igor2",
]


def collect_lib_versions(packages: list[str] | None = None) -> dict[str, str]:
    """Return {package: version} for the tracked libraries actually installed."""
    out: dict[str, str] = {}
    for name in (packages or _TRACKED_LIBS):
        try:
            out[name] = _md.version(name)
        except _md.PackageNotFoundError:
            out[name] = "not installed"
    return out


class Meta(BaseModel):
    """State block 1 - run metadata & provenance."""

    model_config = ConfigDict(extra="forbid")

    sample_name: str = Field(..., description="Human-readable sample identifier.")
    experiment_name: str = Field(..., description="Name of this experimental run / campaign.")
    data_folder: str = Field(..., description="Path to the AFM data-exchange folder for this run.")
    lib_versions: dict[str, str] = Field(
        default_factory=collect_lib_versions,
        description="Installed versions of key libraries, captured for full reconstruction.",
    )
    random_seed: int = Field(
        default=42,
        description="Seed for any stochastic choices (e.g. seed-point selection).",
    )
