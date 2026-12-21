"""Entry point: run the photoKPFM automation on the emulator (hardware comes in Step 9).

Thin wrapper - load config, build ops, wire the emulator specifics, invoke the graph.
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

import states
from graph import build_graph
from ops.emulator import EmulatorOps
from utils.config import load_config
from utils.io_results import save


def _state_models():
    """Every pydantic state class, so the checkpoint serializer recognises them.

    Collected by walking the states/ package, so new substates are covered
    automatically - no 'Deserializing unregistered type ...' warnings, and the
    checkpoint stays loadable when LangGraph tightens msgpack in a future version.
    """
    out = []
    for m in pkgutil.iter_modules(states.__path__):
        mod = importlib.import_module(f"states.{m.name}")
        out += [o for _, o in inspect.getmembers(mod, inspect.isclass)
                if issubclass(o, BaseModel) and o.__module__ == mod.__name__]
    return out


def make_checkpointer():
    """In-memory checkpointer with our state classes registered for (de)serialization."""
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_state_models()))


def prepare_emulator(config_path, h5_path, *, n_seeds=5, n_steps=None,
                     thread_id="emu", checkpointer=None):
    """Build (app, initial_state, cfg) for an emulator run - so you can .invoke OR .stream."""
    state = load_config(config_path)
    emu = EmulatorOps(h5_path)
    measured = emu.measured_wells
    state.candidate_idx = measured          # GP may pick only wells with replay data
    state.processing.align = "none"         # the .h5 carries no topography
    state.acquisition.seeds = measured[:n_seeds]
    max_bo = max(0, len(measured) - n_seeds)
    want = state.acquisition.n_steps if n_steps is None else n_steps
    state.acquisition.n_steps = min(want, max_bo)
    app = build_graph(emu, checkpointer=checkpointer or make_checkpointer())
    limit = 6 * (n_seeds + state.acquisition.n_steps) + 50
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": limit}
    return app, state, cfg


def run_emulator(config_path, h5_path, *, n_seeds=5, n_steps=None, thread_id="emu", save_path=None):
    """Replay-driven run: BO drives, restricted to wells with data. Saves to save_path if given."""
    app, state, cfg = prepare_emulator(config_path, h5_path, n_seeds=n_seeds,
                                       n_steps=n_steps, thread_id=thread_id)
    out = app.invoke(state, cfg)
    if save_path:
        save(out, save_path)
    return out


def run_hardware(config_path, exp, data_folder, *, geometry=None,
                 connection=None, checkpointer=None, thread_id=None, save_path=None):
    """Live run on the microscope. Unlike the emulator, the config is AUTHORITATIVE -
    we only inject what the YAML can't carry: the aespm `exp`, the data_folder, and
    the geometry (stage centers / height calibration / HOPG), which come from preflight.

    Trusts the config: candidate_idx stays None (full library grid), processing.align
    stays 'topography' (real .ibw has topography), seeds + n_steps come from the YAML.
    """
    from ops.hardware import HardwareOps          # lazy: emulator runs need no aespm

    state = load_config(config_path)
    if geometry is not None:
        state.geometry = geometry
    if state.geometry is None:
        raise ValueError("hardware run needs state.geometry (centers_stage, height_cal, "
                         "hopg_coords) - run preflight or pass geometry=")
    if state.afm is None:
        raise ValueError("hardware run needs state.afm (illumination, setpoint_ratio, "
                         "scan geometry) in the config")

    ops = HardwareOps(exp, data_folder, connection=connection)
    app = build_graph(ops, checkpointer=checkpointer or make_checkpointer())
    # stable thread_id + checkpointer => a crashed run resumes by re-invoking with the same id
    n = len(state.acquisition.seeds) + state.acquisition.n_steps
    cfg = {"configurable": {"thread_id": thread_id or state.meta.experiment_name},
           "recursion_limit": 6 * n + 50}
    out = app.invoke(state, cfg)
    if save_path:
        save(out, save_path)
    return out


if __name__ == "__main__":
    import sys
    cfg = sys.argv[1] if len(sys.argv) > 1 else "experiment.yaml"
    h5 = sys.argv[2] if len(sys.argv) > 2 else "../20260311_PEA_BDA_FAPI_3_3.h5"
    out = run_emulator(cfg, h5)
    steps = out["steps"] if isinstance(out, dict) else out.steps
    print(f"done: {len(steps)} steps logged")
