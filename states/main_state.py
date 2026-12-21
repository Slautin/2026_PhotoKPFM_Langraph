"""Top-level single state for the photoKPFM LangGraph automation.

PhKPFMState is one pydantic model composed of typed substates.

config  (set once):  meta, composition, gp, acquisition, processing (+ geometry, afm live-only)
plan:                plan, step_pointer
log:                 steps          (append-only via reducer)
runtime handoff:     next_type, next_target, seed_idx, pending_bo  (scheduler <-> nodes)
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from states.acquisition import Acquisition
from states.afm import AFM
from states.bo import BO
from states.composition import Composition
from states.geometry import Geometry
from states.gp import GPConfig
from states.meta import Meta
from states.processing import Processing
from states.step import Step


class PhKPFMState(BaseModel):
    """Single LangGraph state, composed of typed substates."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    # --- config: set once at init ---
    meta: Meta
    composition: Composition
    gp: GPConfig
    acquisition: Acquisition
    processing: Processing
    geometry: Optional[Geometry] = None   # live-only (stage navigation)
    afm: Optional[AFM] = None             # live-only (hardware settings)

    # --- plan / scheduler control ---
    plan: list[Literal["seed", "bo", "ref"]] = Field(default_factory=list)
    step_pointer: int = Field(default=0, ge=0)     # advances once per executed step

    # --- log (append-only via reducer); current BO = last bo step's snapshot ---
    steps: Annotated[list[Step], operator.add] = Field(default_factory=list)

    # --- transient runtime handoff (overwritten each iteration; no reducer) ---
    next_type: Optional[Literal["seed", "bo", "ref", "done"]] = None  # router signal
    next_target: Optional[int] = None    # well index to measure (None for ref)
    seed_idx: int = Field(default=0, ge=0)   # cursor into resolved seed wells
    pending_bo: Optional[BO] = None      # gp_select -> measure_well snapshot handoff

    # --- setup / runtime (written by pure nodes) ---
    seeds_resolved: Optional[list[int]] = None   # setup: seed specs -> concrete well indices
    candidate_idx: Optional[list[int]] = None    # selectable grid (None = all wells); emulation subset
    result: Optional[BO] = None                  # finalize: final posterior over the whole grid
