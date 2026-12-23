# CLAUDE.md — photoKPFM automation

Context for an agent working in this repo. Read this first, then you can start.

## What this is
A LangGraph automation for a photoconductive-KPFM (photoKPFM) experiment on a
96-well combinatorial perovskite library (PEA / BDA / FAPI ternary). It plans and
runs measurements, uses a **marginalized Gaussian process** to choose the next well
(Bayesian optimization), and logs everything. The SAME graph runs on an **emulator**
(replays stored `.h5` data, no instrument) or on **hardware** (Asylum AFM via `aespm`)
— only the `ops` object differs.

## Environment
- Python 3.10–3.12. Preferred: `uv sync` (creates `.venv`, installs from `uv.lock`).
  On the microscope PC also run `uv sync --extra hardware` (adds `aespm`).
  Pip alternative: `python -m venv .venv && pip install -r requirements.txt`.
- Run with this folder on the path: `uv run python ...`, or `PYTHONPATH=. python ...`
  from inside `phkpfm_langgraph/`.

## Smoke test (emulator — no instrument)
```python
from run import run_emulator
out = run_emulator("experiment.yaml",
                   "<path>/20260311_PEA_BDA_FAPI_3_3.h5",   # replay archive (lives outside the repo)
                   n_seeds=5, n_steps=5, save_path="run_results.json")
```
Or open `notebooks/run_phkpfm.ipynb` (live dashboard + plots).
After editing ANY module, **restart the Jupyter kernel** — Python caches imports.

## Architecture (layers; each may import only the ones to its left)
- `states/`  — one pydantic `PhKPFMState` + typed substates (the data model)
- `utils/`   — pure science: `gp` (marginalized GP), `processing` (ΔSP), `scheduler`,
               `seeds`, `library` (plate grid), `config`, `ibw` (reader),
               `platemap` + `geometry_build` (photo→coords), `plots`, `io_results` (save)
- `ops/`     — instrument boundary: `base` (InstrumentOps protocol + RawScan),
               `emulator` (.h5 replay), `hardware` (aespm)
- `nodes/`   — `_common` (glue), `pure` (setup/scheduler/gp_select/finalize),
               `instrument` (measure_well/measure_ref)
- `graph.py` — `build_graph(ops)` wires the LangGraph
- `run.py`   — `prepare_emulator` / `run_emulator` / `run_hardware` entry points

## The run loop
`setup → scheduler → (router on next_type) → {seed|bo → measure_well, ref → measure_ref,
done → finalize} → back to scheduler`. Only the measure nodes touch `ops` (injected via
`functools.partial`). On `bo` steps `gp_select` runs before `measure_well`.

## Conventions & gotchas — DO NOT break these
- **State is the source of truth.** `save_state(state, "x.json")` dumps the ENTIRE
  state; `load_state` reloads it into a `PhKPFMState`. Don't hand-pick fields.
  `save(state, path)` dispatches: `.h5` → numeric export, else → complete JSON.
- **Plate order is column-major** `A1,B1,…,H1,A2,…,H12`. Well index `i` → `row=i%8`,
  `col=i//8`; `A1 = well 0 = pure PEA (100/0/0)`. `build_library` is aligned
  index-for-index with the physical plate / the `.h5` `coord_array` / the emulator.
  **Do not reorder it.** Composition components are listed in fill order `[PEA, BDA, FA]`.
- **The GP is marginalized** over (lengthscale, signal scale, noise) by quadrature —
  NOT a MAP point estimate. It needs the tiny jitter in `PhotoGP.forward` (already
  there) or Cholesky fails. It reports posterior-weighted hyperparameters per fit;
  these are stored in each BO snapshot and plotted.
- **ΔSP** = stat(light) − stat(dark) per pixel; the same `compute_dsp` is used live and
  in reconstruction. The emulator has no topography → `processing.align="none"`.
- **Scan stores a file reference** (`path`) + stats, not pixels. `Scan.params` =
  COMMANDED settings (from `afm` config); `Scan.metadata` = REALIZED `.ibw` header —
  never mix them.
- **Hardware currently sends** illumination, illumination_delay, nap_tip_voltage, and
  setpoint (= setpoint_ratio × measured amplitude). It does NOT send scan geometry,
  `kpfm_mode`, or `withdraw_m` — those are inherited from the Asylum UI / recorded as
  nominal. (See `ops/hardware.py`.)
- **Dark-pass sequence** (per well): `move_and_approach` does SampleHeight → stage move →
  `StartApproach` → setpoint/trigger; then `acquire_scan('dark')` does `SimpleEngageMe`
  (engage feedback) → light off → `ElectricalSingleForce` (force curve to find the nap
  position) → NapTipVoltage → ElectricalTune → center phase → ScanDown. The `light` pass
  reuses this tune. Scan files are read by waiting for a new OR updated `.ibw` to go stable
  (Asylum overwrites filenames) — not by filename alone.
- **Emulator** restricts candidate wells to those with data (`candidate_idx`) and caps
  `n_steps` so seeds + bo stay within unique wells.

## Geometry preflight (hardware only)
`build_geometry(photo, fiducial_stage_coords, fiducial_spacing_mm=80, hopg_stage=..., height_cal=...)`
→ full `Geometry`. The photo needs the 8×12 grid (9 mm pitch = the scale) plus **2 purple
fiducials on the left edge**; two fiducial **stage touches** anchor glass→stage.
See `utils/platemap.py` / `utils/geometry_build.py`. `run_hardware` requires a `Geometry`.

## Verify any change
Re-run the emulator smoke test — it exercises states, utils, ops, nodes, graph, run,
and save. It should finish with no errors and write `run_results.json`.

## Status / remaining (optional)
- Emulator path: tested end-to-end (with checkpointing).
- Hardware path: written, structurally verified, but NOT yet instrument-tested — needs
  a live `aespm` session to confirm timings, channel names, and action names.
- Not done yet: retry edge for failed scans; sending scan geometry / withdraw / mode to
  the instrument; an on-instrument dry-run.

## Note on the Claude-bridge sandbox (if a session is linked to this computer)
The mounted-folder bridge can read/write files but **cannot create a venv or run
`git commit`** there (it restricts the deletions those need). Do environment setup and
git in a normal terminal on the machine.
