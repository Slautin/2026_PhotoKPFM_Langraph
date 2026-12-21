"""Step substate - one entry in the executed sequence.

type is the planned kind (seed / bo / ref):
  seed, bo -> carry a `well` (dark + light); bo also carries a `bo` snapshot
  ref      -> carries a `ref` (dark-only HOPG scan)
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from states.bo import BO
from states.scan import Scan
from states.well import Well


class Step(BaseModel):
    """One executed step: a well measurement, a bo iteration, or a ref (pure data)."""

    model_config = ConfigDict(extra="forbid")

    number: int = Field(..., ge=0, description="Position in the executed sequence.")
    type: Literal["seed", "bo", "ref"] = Field(..., description="Planned step type.")
    well: Optional[Well] = Field(default=None, description="Measurement for seed/bo steps.")
    ref: Optional[Scan] = Field(default=None, description="Dark HOPG scan for ref steps.")
    bo: Optional[BO] = Field(default=None, description="GP iteration snapshot (bo steps only).")
    status: Literal["ok", "failed", "skipped", "retry"] = "ok"

    @model_validator(mode="after")
    def _check_payload(self) -> "Step":
        if self.type == "ref":
            if self.ref is None:
                raise ValueError("ref step requires `ref` (dark HOPG scan)")
            if self.well is not None or self.bo is not None:
                raise ValueError("ref step must not carry `well` or `bo`")
        else:  # seed or bo
            if self.well is None:
                raise ValueError(f"{self.type} step requires `well`")
            if self.ref is not None:
                raise ValueError(f"{self.type} step must not carry `ref`")
            if self.type == "seed" and self.bo is not None:
                raise ValueError("seed step must not carry `bo`")
        return self
