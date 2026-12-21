"""Pure nodes: setup, scheduler, gp_select, finalize.

No instrument access - each is state -> partial update, so each is unit-testable
without the graph. The measure nodes (ops) live separately in nodes/instrument.py.
"""
from __future__ import annotations

import numpy as np

from states.bo import BO
from states.main_state import PhKPFMState
from utils.gp import fit_gp, select_next
from utils.scheduler import build_plan
from utils.seeds import resolve_seeds


# ---- shared helpers (gp_select + finalize both fit the GP on the log) ----
def _fit_from_log(state: PhKPFMState):
    """Gather measured (well_idx, ΔSP) from the step log and fit the GP over X_gp."""
    X = state.composition.X_gp
    measured_idx, dsp_mV = [], []
    for st in state.steps:
        if st.well is not None:                        # seed/bo steps carry a Well; ref does not
            measured_idx.append(st.well.well_idx)
            dsp_mV.append(st.well.dsp.value * 1000.0)   # Well.dsp.value is volts -> mV for the GP
    post = fit_gp(X[measured_idx], dsp_mV, X, state.gp)
    return post, measured_idx


def _snapshot(state: PhKPFMState, post: dict, measured_idx: list[int]) -> BO:
    """Freeze the live posterior + MU pick into a BO (grid restricted to candidate_idx)."""
    X = state.composition.X_gp
    latent = np.asarray(post["latent_sd_mV"], float)
    cand = state.candidate_idx if state.candidate_idx is not None else list(range(len(X)))
    sel = np.full(len(X), -np.inf)
    sel[cand] = latent[cand]                            # only selectable wells compete
    nxt = select_next(sel, measured_idx, state.acquisition.allow_resampling)
    return BO(
        hyperparams={**post["hyperparams"], "seed_scale_mV": post["seed_scale_mV"]},
        mean=post["mean_mV"], var=latent ** 2, acq=latent,
        new_measurement_sd=post["new_measurement_sd_mV"],
        next_idx=nxt, measured_idx=measured_idx, available_idx=list(cand),
    )


# ---- nodes ----
def setup(state: PhKPFMState) -> dict:
    """Init once: resolve seeds, build the plan, reset cursors."""
    comp = state.composition
    seeds = resolve_seeds(state.acquisition.seeds, comp.composition_map, comp.components)
    if state.candidate_idx is not None:                 # emulation: seeds must have data
        missing = [s for s in seeds if s not in set(state.candidate_idx)]
        if missing:
            raise ValueError(f"seed wells {missing} are not in the candidate set")
    plan = build_plan(len(seeds), state.acquisition.n_steps, state.acquisition.ref_interval)
    return {"seeds_resolved": seeds, "plan": plan, "step_pointer": 0, "seed_idx": 0}


def scheduler(state: PhKPFMState) -> dict:
    """The hub: read plan[step_pointer], emit the next step type + target, advance."""
    p = state.step_pointer
    if p >= len(state.plan):
        return {"next_type": "done"}
    kind = state.plan[p]
    upd = {"next_type": kind, "step_pointer": p + 1, "next_target": None, "pending_bo": None}
    if kind == "seed":
        upd["next_target"] = state.seeds_resolved[state.seed_idx]
        upd["seed_idx"] = state.seed_idx + 1
    # ref -> target stays None; bo -> gp_select fills next_target
    return upd


def gp_select(state: PhKPFMState) -> dict:
    """bo only: fit GP on the log, pick argmax latent SD, hand off target + snapshot."""
    post, measured_idx = _fit_from_log(state)
    bo = _snapshot(state, post, measured_idx)
    return {"next_target": bo.next_idx, "pending_bo": bo}


def finalize(state: PhKPFMState) -> dict:
    """Close out: final posterior over the whole grid, incorporating every measurement."""
    post, measured_idx = _fit_from_log(state)
    return {"result": _snapshot(state, post, measured_idx)}
