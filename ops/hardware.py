"""Hardware instrument op: the aespm implementation of InstrumentOps.

Mirrors the proven sequence in 032026_photoKPFM-ternary.ipynb
(run_move_and_approach + kpfm_dark_light), refactored to the ops boundary so the
SAME graph runs live or on the emulator - only which ops you pass to build_graph.

NOTE: cannot be tested without the microscope. Verified here only structurally
(protocol conformance + the plane fit); it needs a dry-run on the instrument.
"""
from __future__ import annotations

import os
import time
from typing import Optional

import aespm as ae
import numpy as np

from ops.base import RawScan
from states.afm import AFM
from states.geometry import Geometry
from utils.ibw import load_frame

# fixed settle times copied from the notebook (seconds)
_TUNE_SETTLE = 15.0      # after DoTuneMove, before electrical tune
_APPROACH_SETTLE = 3.0   # after setpoint/trigger, before scanning


class HardwareOps:
    """Drives an Asylum AFM through aespm. One instance per run/session.

    exp         : a configured aespm.Experiment (used for .execute named actions).
    data_folder : the data-exchange folder where each scan's .ibw is written.
    connection  : aespm connection (None = local control PC; set for remote).
    meter_path  : buffer file read back by GetMeter() (amplitude -> setpoint).
    """

    def __init__(self, exp, data_folder, *, connection=None,
                 stage_move_sign=(-1.0, -1.0),
                 meter_path=r"C:\Users\Asylum User\Documents\buffer\Meter.ibw"):
        self.exp = exp
        self.data_folder = data_folder
        self.conn = connection
        self.meter_path = meter_path
        # Per-axis sign mapping encoder-read direction -> move-command direction.
        # aespm.move_stage picks its direction from BUTTONS (x>0 -> MoveStageLeft,
        # y>0 -> MoveStageDown), which run OPPOSITE to StagePositionX/Y on this stage,
        # so the default is (-1, -1). Re-calibrate with the jog test if a +step makes the
        # reading go the wrong way, and flip the affected axis.
        self.stage_move_sign = np.asarray(stage_move_sign, float)
        self._current_loc = np.zeros(2)   # last-COMMANDED xy (logging only; not used to size moves)
        self._plane = None                # cached height plane-fit coeffs (a, b, c)

    # ---------- helpers ----------
    def _sample_height(self, geometry: Geometry, xy) -> float:
        """Sample height at xy from a flat-plane fit to geometry.height_cal (M,3: x,y,h).

        Replaces the notebook's f_interp; a plane EXTRAPOLATES safely beyond the
        calibration points (your 'fit by the flat surface' note). Coeffs cached.
        """
        hc = np.asarray(geometry.height_cal, float)
        if self._plane is None:
            A = np.c_[hc[:, 0], hc[:, 1], np.ones(len(hc))]      # h = a*x + b*y + c
            self._plane, *_ = np.linalg.lstsq(A, hc[:, 2], rcond=None)
        a, b, c = self._plane
        return float(a * xy[0] + b * xy[1] + c)

    def _read_meter(self):
        """Read the deflection meter (amplitude at index 2). Mirrors exp.read_meter()."""
        ae.write_spm(commands="GetMeter()", connection=self.conn)
        return ae.ibw_read(self.meter_path, lines=True, connection=self.conn)

    def _read_stage(self) -> np.ndarray:
        """Actual stage xy (m) from the controller - the single source of truth for moves.

        Moves are relative (ae.move_stage takes a displacement), so every step is sized
        from where the stage ACTUALLY is, never from bookkeeping. This self-corrects
        residual/backlash and removes the old 'assume we start at (0,0)' first-move bug.
        """
        xy = ae.read_spm(key=["StagePositionX", "StagePositionY"], connection=self.conn)
        return np.asarray(xy, float).ravel()

    def _scan_and_read(self, direction: str, afm: Optional[AFM], timeout=1200.0) -> RawScan:
        """Trigger one scan (ScanDown/ScanUp), wait for the new .ibw, read it via load_frame.

        Reading through load_frame (not aespm's dat.data[-1]) keeps live acquisition
        and offline reconstruction on the SAME reader.
        """
        before = set(ae.get_files(path=self.data_folder))        # snapshot before scanning
        self.exp.execute(direction, wait=2)                      # ScanDown / ScanUp
        t0 = time.time()
        new = []
        while time.time() - t0 < timeout:                        # wait for a NEW file to appear
            new = [f for f in ae.get_files(path=self.data_folder) if f not in before]
            if new:
                break
            time.sleep(1.0)
        if not new:
            raise TimeoutError(f"{direction}: no new .ibw within {timeout}s")
        path = new[0]
        extra = (afm.extra if afm else {})
        sp, topo, meta = load_frame(
            path,
            sp_channel=extra.get("sp_channel", "NapPotentialRetrace"),
            topo_channel=extra.get("topo_channel", "HeightRetrace"),
        )
        return RawScan(sp=sp, topo=topo, filename=os.path.basename(path), metadata=meta)

    def _set_illumination(self, level):
        ae.write_spm(f'irpxl_WriteValue("Illumination", {level})\n', wait=1, connection=self.conn)

    def move_stage_to(self, xy) -> np.ndarray:
        """Move the stage to an ABSOLUTE target xy (m), sized from the ACTUAL position.

        The one bare stage-move primitive - no height, no approach, no setpoint, just motion.
        The relative step is sized from a live read (self-correcting; no 'start at (0,0)'
        assumption). move_and_approach and acquire_reference build on it; preflight /
        alignment / jog notebooks call it directly. Returns the post-move stage read.
        """
        target = np.asarray(xy, float).ravel()
        step = target - self._read_stage()                       # size the step from the ACTUAL position
        if step.any():                                           # only move if we actually shifted
            self.exp.execute('EnableStage', wait=8)
            # apply the per-axis sign: move-command direction vs encoder-read direction
            ae.move_stage(distance=self.stage_move_sign * step, connection=self.conn)
        self._current_loc = target                               # last-commanded (logging only)
        return self._read_stage()

    # ---------- InstrumentOps ----------
    def move_and_approach(self, well_idx: int, afm: AFM, geometry: Optional[Geometry]) -> None:
        """Set sample height, drive to the well's stage xy, re-approach to a fresh setpoint."""
        next_loc = np.asarray(geometry.centers_stage[well_idx], float)
        self.exp.execute('SampleHeight', self._sample_height(geometry, next_loc))
        self.move_stage_to(next_loc)                             # bare stage move (read-then-step)

        amp = float(self._read_meter()[2])                       # free-air amplitude
        scale = 1e-3 if amp > 10 else 1.0                        # notebook's mV/V unit switch
        setpoint = amp * afm.setpoint_ratio * scale
        self.exp.execute('SetpointAC',   setpoint, wait=0.5)
        self.exp.execute('TriggerPoint', setpoint, wait=0.5)     # KPFM trigger point
        time.sleep(_APPROACH_SETTLE)

    def acquire_scan(self, condition, afm: AFM) -> RawScan:
        """One frame. 'dark' tunes KPFM then scans down; 'light' illuminates then scans up."""
        if condition == "dark":
            self._set_illumination(0)
            # KPFM electrical tune (once, on the dark pass) - from kpfm_dark_light
            ae.write_spm('ARExecuteControl("DoTuneMove_0","ElectricPanel",0,"")',
                         wait=10, connection=self.conn)
            time.sleep(_TUNE_SETTLE)
            self.exp.execute('NapTipVoltage', value=afm.nap_tip_voltage_v, wait=0.5)
            self.exp.execute('ElectricalTune', wait=1.5)
            self.exp.execute('ElectricalTuneCenterPhase', wait=1.5)
            raw = self._scan_and_read('ScanDown', afm)
        else:  # light - reuse the dark-pass tune, just switch the light on and settle
            self._set_illumination(afm.illumination)
            time.sleep(afm.illumination_delay_s)                 # wait_between
            raw = self._scan_and_read('ScanUp', afm)
            self._set_illumination(0)                            # light off after the pass
        return raw

    def acquire_reference(self, afm: AFM, geometry: Optional[Geometry]) -> RawScan:
        """HOPG reference: move to hopg_coords, ONE dark scan (HOPG is inert to light).

        NOT in the original runs - extrapolated for the calibration step. Logged for
        offline Fermi-level reference; never fed to the GP.
        """
        if geometry is None or geometry.hopg_coords is None:
            raise ValueError("HOPG reference requires geometry.hopg_coords")
        hopg = np.asarray(geometry.hopg_coords, float)
        self.move_stage_to(hopg)                                 # bare stage move (read-then-step)
        self._set_illumination(0)
        return self._scan_and_read('ScanDown', afm)

    def read_stage_position(self) -> np.ndarray:
        """Actual stage xy (m) read from the controller - the source of truth for moves."""
        return self._read_stage()
