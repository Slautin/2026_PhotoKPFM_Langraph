"""Instrument nodes: the ONLY nodes that touch the microscope (via injected ops).

Each is thin by design - a couple of ops calls + one _common call - because all the
"results -> state" conversion lives in nodes/_common.py. `ops` is injected at graph
build time (functools.partial), so the same node runs live or on the emulator.
"""
from __future__ import annotations

from nodes._common import build_scan, build_well, make_step, scan_params
from ops.base import InstrumentOps
from states.main_state import PhKPFMState


def measure_well(state: PhKPFMState, *, ops: InstrumentOps) -> dict:
    """Measure one library well (seed OR bo): move, scan dark + light, build the Well.

    next_target is set by the scheduler (seed) or gp_select (bo); pending_bo is the GP
    snapshot for a bo step (None for seed). The step type comes straight from next_type,
    so this one node serves both branches and the Step validator enforces the payload.
    """
    target = state.next_target
    ops.move_and_approach(target, state.afm, state.geometry)
    dark = ops.acquire_scan("dark", state.afm)
    light = ops.acquire_scan("light", state.afm)
    comp = state.composition.composition_map[target].tolist()
    well = build_well(dark, light, state.processing,
                      well_idx=target, afm=state.afm, composition=comp)
    return make_step(state, state.next_type, well=well, bo=state.pending_bo)


def measure_ref(state: PhKPFMState, *, ops: InstrumentOps) -> dict:
    """Measure the HOPG reference: ONE dark scan (HOPG doesn't react to light)."""
    raw = ops.acquire_reference(state.afm, state.geometry)
    scan = build_scan(raw, scan_params("dark", state.afm),
                      crop_border=state.processing.crop_border)
    return make_step(state, "ref", ref=scan)
