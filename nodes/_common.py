"""Shared node helpers: turn instrument/domain results into LangGraph state updates.

Lives in nodes/ (not utils/) because these helpers know the graph contract - the
`steps` append-channel and Step.number = len(steps). utils/ stays orchestration-
agnostic: it manipulates arrays and returns domain objects, never the state envelope.

Reuse across the measure nodes:
  ref step        -> build_scan(one dark HOPG RawScan) -> make_step(ref=scan)
  seed / bo step  -> build_well(dark, light)           -> make_step(well=well, bo=...)
"""
from __future__ import annotations

from typing import Optional

from ops.base import RawScan
from states.afm import AFM
from states.bo import BO
from states.frame_stats import FrameStats
from states.processing import Processing
from states.scan import Scan
from states.scan_params import ScanParams
from states.step import Step
from states.well import Well
from utils.processing import compute_dsp


def scan_params(condition: str, afm: Optional[AFM]) -> ScanParams:
    """Parameters we DELIBERATELY SET for one scan (the intended command).

    Sourced only from the run config (`afm`, from YAML) + `condition`. It never reads
    the instrument header: the ACTUAL realized values (ScanSize, ScanRate, ...) are
    kept separately in Scan.metadata. So each scan records both what we commanded
    (here) and what the instrument actually did (Scan.metadata) - e.g. commanded
    scan_rate 1.0 vs realized 1.0016 - and procedure knobs the header never stores
    (wait_between) still have a home. The emulator passes afm=None -> config fields
    are None; illumination still follows the dark/light condition.
    """
    light = condition == "light"
    return ScanParams(
        illumination=(afm.illumination if (light and afm) else (1.0 if light else 0.0)),
        scan_direction=("up" if light else "down"),        # protocol: dark=ScanDown, light=ScanUp
        dz=(afm.lift_height_m if afm else None),
        setpoint=(afm.setpoint_ratio if afm else None),
        trigger_point=(afm.trigger_point if afm else None),
        scan_rate=(afm.scan_rate_hz if afm else None),     # intended; realized is in Scan.metadata
        wait_between=(afm.illumination_delay_s if (light and afm) else None),
    )


def build_scan(raw: RawScan, params: ScanParams, *, crop_border: int = 0) -> Scan:
    """RawScan (arrays) -> lightweight Scan (file reference + descriptors).

    FrameStats summarise the SP image (cropped to the usable area); the pixels are
    NOT stored - `raw.filename` is the .ibw they can be reloaded from via load_frame.
    """
    stats = FrameStats.from_image(raw.sp, crop_border=crop_border)
    return Scan(path=raw.filename, metadata=raw.metadata, stats=stats, params=params)


def build_well(
    dark: RawScan,
    light: RawScan,
    cfg: Processing,
    *,
    well_idx: int,
    afm: Optional[AFM] = None,
    composition: Optional[list[float]] = None,
) -> Well:
    """dark + light RawScans -> Well with its ΔSP (the fast-screen measurement).

    One compute_dsp call (the exact function reconstruction uses); both frames are
    summarised with build_scan over the identical crop so stats & ΔSP share an area.
    """
    dsp = compute_dsp(dark.sp, light.sp, cfg, dark_topo=dark.topo, light_topo=light.topo)
    return Well(
        well_idx=well_idx,
        composition=composition,
        dark=build_scan(dark, scan_params("dark", afm), crop_border=cfg.crop_border),
        light=build_scan(light, scan_params("light", afm), crop_border=cfg.crop_border),
        dsp=dsp,
    )


def make_step(
    state,
    step_type: str,
    *,
    well: Optional[Well] = None,
    ref: Optional[Scan] = None,
    bo: Optional[BO] = None,
) -> dict:
    """Build the Step for this iteration and return the partial state update.

    Step.number is the position in the executed log (len(steps)), decoupled from the
    scheduler's step_pointer. The {'steps': [step]} dict is appended by the reducer
    from Step 3 - this helper never mutates state in place.
    """
    step = Step(number=len(state.steps), type=step_type, well=well, ref=ref, bo=bo)
    return {"steps": [step]}
