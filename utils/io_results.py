"""Save a finished (or in-progress) run.

save_state  -> the ENTIRE state as JSON: complete and reloadable (config, every
               FrameStats, scan params, BO snapshots, result). This is the record.
save_run    -> an optional .h5 numeric export (arrays only), handy for analysis.
save        -> dispatches on the file extension (.h5 -> save_run, else save_state).
"""
import json
from pathlib import Path

import h5py
import numpy as np

from states.main_state import PhKPFMState


def _as_state(state):
    return state if isinstance(state, PhKPFMState) else PhKPFMState(**dict(state))


def save_state(state, path):
    """Dump the complete state to JSON (everything the run computed; reload with load_state)."""
    Path(path).write_text(_as_state(state).model_dump_json(indent=2))
    return path


def load_state(path):
    """Reload a saved run into a PhKPFMState (for analysis or resume)."""
    return PhKPFMState.model_validate_json(Path(path).read_text())


def save(state, path):
    """Save the run; .h5 -> numeric export, anything else -> complete JSON state."""
    return save_run(state, path) if str(path).endswith(".h5") else save_state(state, path)

def _g(state, k, default=None):
    if isinstance(state, dict):
        return state.get(k, default)
    return getattr(state, k, default)


def save_run(state, path):
    """Write the run to `path` (.h5). Accepts the state as a dict or a PhKPFMState."""
    comp = _g(state, "composition")
    steps = _g(state, "steps")
    result = _g(state, "result")
    geom = _g(state, "geometry")
    meta = _g(state, "meta")
    str_dt = h5py.string_dtype()

    with h5py.File(path, "w") as f:
        # --- config echo ---
        m = f.create_group("meta")
        m.attrs["sample_name"] = getattr(meta, "sample_name", "")
        m.attrs["experiment_name"] = getattr(meta, "experiment_name", "")
        c = f.create_group("composition")
        c.create_dataset("composition_map", data=np.asarray(comp.composition_map))
        c.create_dataset("X_gp", data=np.asarray(comp.X_gp))
        c.create_dataset("components", data=np.array(comp.components, dtype=str_dt))
        if geom is not None:
            gg = f.create_group("geometry")
            gg.create_dataset("coord_array", data=np.asarray(geom.coord_array))
            if geom.centers_stage is not None:
                gg.create_dataset("centers_stage", data=np.asarray(geom.centers_stage))
        f.create_dataset("plan", data=np.array(_g(state, "plan"), dtype=str_dt))

        # --- per-step log (one row per executed step) ---
        sg = f.create_group("steps")
        n = len(steps)
        types = np.array([s.type for s in steps], dtype=str_dt)
        status = np.array([s.status for s in steps], dtype=str_dt)
        well_idx = np.array([s.well.well_idx if s.well else -1 for s in steps])
        dsp_val = np.array([s.well.dsp.value if s.well else np.nan for s in steps])
        dsp_sig = np.array([s.well.dsp.sigma if s.well else np.nan for s in steps])
        dark_fn = np.array([s.well.dark.path if s.well else (s.ref.path if s.ref else "") for s in steps], dtype=str_dt)
        light_fn = np.array([s.well.light.path if s.well else "" for s in steps], dtype=str_dt)
        for name, arr in [("type", types), ("status", status), ("well_idx", well_idx),
                          ("dsp_value", dsp_val), ("dsp_sigma", dsp_sig),
                          ("dark_fn", dark_fn), ("light_fn", light_fn)]:
            sg.create_dataset(name, data=arr)

        # --- BO snapshots (one per bo step): the live posterior at selection time ---
        bo_steps = [s for s in steps if s.bo is not None]
        if bo_steps:
            bg = f.create_group("bo")
            bg.create_dataset("step_number", data=np.array([s.number for s in bo_steps]))
            bg.create_dataset("next_idx", data=np.array([s.bo.next_idx for s in bo_steps]))
            bg.create_dataset("mean", data=np.stack([np.asarray(s.bo.mean) for s in bo_steps]))
            bg.create_dataset("var", data=np.stack([np.asarray(s.bo.var) for s in bo_steps]))
            for key in ("lengthscale", "lengthscale_sd", "signal_scale_mV",
                        "signal_scale_sd_mV", "noise_fraction", "noise_fraction_sd", "seed_scale_mV"):
                bg.create_dataset("hyper_" + key,
                                  data=np.array([s.bo.hyperparams.get(key, np.nan) for s in bo_steps]))

        # --- final GP reconstruction over the whole grid ---
        if result is not None:
            rg = f.create_group("result")
            rg.create_dataset("mean", data=np.asarray(result.mean))
            rg.create_dataset("var", data=np.asarray(result.var))
            rg.attrs["next_idx"] = int(result.next_idx)
            rg.create_dataset("measured_idx", data=np.array(result.measured_idx))
    return path
