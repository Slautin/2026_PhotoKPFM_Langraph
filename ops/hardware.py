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
from pathlib import Path
from typing import Optional

import aespm as ae
import numpy as np

from ops.base import RawScan
from states.afm import AFM
from states.geometry import Geometry
from utils.ibw import load_frame

# fixed settle times copied from the notebook (seconds)
_STAGE_SETTLE = 4.0       # after the stage move, before StartApproach (from exp.stage)
_APPROACH_SETTLE = 3.0    # after setpoint/trigger, before scanning
_ENGAGE_SETTLE = 1.0      # after SimpleEngageMe, let feedback settle
_FORCE_SETTLE = 2.0       # after the electrical force curve, before the tune
_FILE_STABLE_S = 1.0      # a new/updated .ibw must hold this long to count as finished
_FILE_POLL_S = 0.5        # folder re-scan interval while waiting for the scan file

# stage-move guards (see move_stage_to): a move is sized from a LIVE read, so a bad
# read (stale / zeros / NaN) would size a wrong step and walk the stage off-plate.
_STAGE_TOL_M = 100e-6     # acceptable landing error after a move (calib verify was ~0.9 um)
_STAGE_MAX_STEP_M = 0.15  # backstop: refuse any single commanded step bigger than this
_STAGE_MAX_CORR = 4       # closed-loop correction attempts, then ABORT (never loop on a bad read)
_STAGE_READBACK_S = 10.0  # settle after a move BEFORE reading back (so verify never reads mid-travel)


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
        self._current_loc = np.zeros(2)   # last-COMMANDED xy; also a sanity reference for the next read
        self._have_loc = False            # True once we have commanded at least one move this session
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

    def _snapshot_ibw(self, folder):
        """{resolved_path: (size, mtime)} for every .ibw in folder; empty if missing.

        Pre-scan snapshot for _wait_new_stable_ibw. aespm's ae.get_files shells out to
        Windows `dir /b` with check=True, which RAISES on an empty folder; listing with
        pathlib instead yields an empty dict (-> a clean timeout, not a crash).
        """
        out = {}
        for p in Path(folder).glob("*.ibw"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            out[p.resolve()] = (st.st_size, st.st_mtime)
        return out

    def _wait_new_stable_ibw(self, folder, before, wait_max):
        """Wait for a NEW or UPDATED .ibw to appear and go stable; return its Path.

        Asylum often OVERWRITES the same filename each scan, so a bare new-name check
        misses it - we key on (size, mtime) vs the pre-scan snapshot. A file counts as
        finished once it differs from the snapshot and then holds unchanged for
        _FILE_STABLE_S (so we never read a half-written frame). Local filesystem
        (connection is None), which is how the control PC runs.
        """
        root = Path(folder)
        deadline = time.time() + wait_max
        cand = {}
        while time.time() < deadline:
            for p in root.glob("*.ibw"):
                if not p.is_file():
                    continue
                rp = p.resolve()
                try:
                    st = rp.stat()
                except OSError:
                    continue
                key = (st.st_size, st.st_mtime)
                if before.get(rp) == key:                    # unchanged since before -> skip
                    continue
                old = cand.get(rp)
                now = time.time()
                if old is None or old[:2] != key:
                    cand[rp] = (key[0], key[1], now)         # (re)start stability timer
                elif key[0] > 0 and now - old[2] >= _FILE_STABLE_S:
                    return rp                                # stable -> done
            time.sleep(_FILE_POLL_S)
        raise TimeoutError(
            f"no new/updated stable .ibw in {root} within {wait_max:.0f}s "
            f"(is this the folder AR saves scans to?)")

    def _read_stage(self) -> np.ndarray:
        """Actual stage xy (m) from the controller - the single source of truth for moves.

        Moves are relative (ae.move_stage takes a displacement), so every step is sized
        from where the stage ACTUALLY is, never from bookkeeping. This self-corrects
        residual/backlash and removes the old 'assume we start at (0,0)' first-move bug.
        """
        xy = ae.read_spm(key=["StagePositionX", "StagePositionY"], connection=self.conn)
        return np.asarray(xy, float).ravel()

    def _scan_and_read(self, direction: str, afm: Optional[AFM], timeout=None) -> RawScan:
        """Trigger one scan (ScanDown/ScanUp), wait for its .ibw, read it via load_frame.

        The wait detects a NEW or UPDATED .ibw (Asylum overwrites filenames) and holds
        until it stops growing. timeout defaults to 2x the nominal scan time (>= 60 s);
        reading through load_frame keeps live acquisition and offline reconstruction on
        the SAME reader.
        """
        folder = self.data_folder
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"data folder not found: {folder}")
        if timeout is None:                                      # scale with scan time
            # KPFM scans TWO passes per line (main + nap), so a frame is ~2x a topo frame;
            # factor 4 = 2 passes x 2 safety. scan_rate_hz is the COMMANDED config, not the
            # realized rate, so clamp to <=1 Hz (never assume faster than the UI) and keep a
            # hard 600 s floor so a stale/absent rate can't shrink the wait below a safe min.
            if afm is not None:
                rate = min(float(afm.scan_rate_hz), 1.0) if afm.scan_rate_hz else 0.5
                timeout = max(600.0, 4.0 * float(afm.scan_pixels) / rate)
            else:
                timeout = 1200.0
        before = self._snapshot_ibw(folder)
        self.exp.execute(direction, wait=2)                      # ScanDown / ScanUp
        path = self._wait_new_stable_ibw(folder, before, timeout)
        extra = (afm.extra if afm else {})
        sp, topo, meta = load_frame(
            str(path),
            sp_channel=extra.get("sp_channel", "Potential"),
            topo_channel=extra.get("topo_channel", "Height"),
        )
        return RawScan(sp=sp, topo=topo, filename=os.path.basename(str(path)), metadata=meta)

    def _set_illumination(self, level):
        ae.write_spm(f'irpxl_WriteValue("Illumination", {level})\n', wait=1, connection=self.conn)

    def _read_stage_checked(self, expect=None) -> np.ndarray:
        """_read_stage() with a sanity gate, so a bad read never SIZES a move.

        Rejects a non-finite read, and (when `expect` is given, i.e. not the first move of
        the session) a read that is more than _STAGE_MAX_STEP_M from the last COMMANDED
        position - the signature of a stale/zeroed read. Raises instead of returning a value
        the caller would turn into a large wrong step.
        """
        xy = self._read_stage()
        if not np.all(np.isfinite(xy)):
            raise RuntimeError(f"stage read returned non-finite {xy}")
        if expect is not None:
            off = float(np.linalg.norm(xy - np.asarray(expect, float).ravel()))
            if off > _STAGE_MAX_STEP_M:
                raise RuntimeError(
                    f"stage read {xy.round(5)} is {off * 1e3:.0f} mm from the last commanded "
                    f"position {np.asarray(expect).round(5)}; aborting rather than sizing a "
                    f"move from a bad read")
        return xy

    def move_stage_to(self, xy, *, verify=True) -> np.ndarray:
        """Move the stage to an ABSOLUTE target xy (m), sized from the ACTUAL position.

        The one bare stage-move primitive - no height, no approach, no setpoint, just motion.
        The relative step is sized from a live read (self-correcting; no 'start at (0,0)'
        assumption). With verify=True (default) the move is CLOSED-LOOP: after commanding it,
        read back and, if still outside _STAGE_TOL_M, correct - up to _STAGE_MAX_CORR times,
        then ABORT. This catches a bad read (stale/zeros) that would otherwise size a wrong
        step and walk the stage off-plate. Pass verify=False for the jog / sign-calibration
        test, where you WANT to see where a raw single step actually lands (a wrong sign must
        not be 'corrected' into a runaway). move_and_approach / acquire_reference build on it.
        Returns the post-move stage read.
        """
        target = np.asarray(xy, float).ravel()
        expect = self._current_loc if self._have_loc else None   # None on the first move of the session
        pos = self._read_stage_checked(expect)
        for _ in range(_STAGE_MAX_CORR + 1):
            step = target - pos                                  # size from the ACTUAL position
            print(f"[stage] read={pos.round(5)} target={target.round(5)} "
                  f"step={step.round(5)} (|{np.linalg.norm(step) * 1e3:.1f}| mm)")
            if np.linalg.norm(step) < _STAGE_TOL_M:              # already there
                break
            if np.linalg.norm(step) > _STAGE_MAX_STEP_M:         # gross backstop
                raise RuntimeError(
                    f"refusing a {np.linalg.norm(step) * 1e3:.0f} mm stage step "
                    f"(cap {_STAGE_MAX_STEP_M * 1e3:.0f} mm): read={pos.round(5)} target={target.round(5)}")
            self.exp.execute('EnableStage', wait=8)
            # apply the per-axis sign: move-command direction vs encoder-read direction
            ae.move_stage(distance=self.stage_move_sign * step, connection=self.conn)
            self._current_loc, self._have_loc = target, True     # last-commanded
            time.sleep(_STAGE_READBACK_S)                       # let the stage FINISH before reading back
            if not verify:
                return self._read_stage()
            pos = self._read_stage_checked(target)               # read back; expect we are AT target now
        err = float(np.linalg.norm(pos - target))
        if err > _STAGE_TOL_M:
            raise RuntimeError(
                f"stage failed to reach {target.round(5)}; last read {pos.round(5)} "
                f"(err {err * 1e3:.1f} mm) after {_STAGE_MAX_CORR} corrections")
        self._current_loc, self._have_loc = target, True
        return pos

    # ---------- InstrumentOps ----------
    def _approach_at(self, xy, height_m: float, afm: AFM) -> None:
        """Shared approach core: set sample height, drive to xy, coarse-engage, set setpoint/trigger.

        Mirrors the proven run_move_and_approach + stage() sequence:
        SampleHeight -> (EnableStage + move) -> settle -> StartApproach -> setpoint/trigger.
        Used by both library wells (plane-fit height) and the HOPG reference (its own height).
        """
        self.exp.execute('SampleHeight', float(height_m))        # height first
        self.move_stage_to(np.asarray(xy, float))                # EnableStage + move (read-then-step)
        time.sleep(_STAGE_SETTLE)                                # settle, as in exp.stage()
        self.exp.execute('StartApproach', wait=60)               # coarse engage

        amp = float(self._read_meter()[2])                       # amplitude after approach
        scale = 1e-3 if amp > 10 else 1.0                        # notebook's mV/V unit switch
        setpoint = amp * afm.setpoint_ratio * scale
        self.exp.execute('SetpointAC',   setpoint, wait=0.5)
        self.exp.execute('TriggerPoint', setpoint, wait=0.5)     # KPFM trigger point
        time.sleep(_APPROACH_SETTLE)

    def move_and_approach(self, well_idx: int, afm: AFM, geometry: Optional[Geometry]) -> None:
        """Drive to the well's stage xy and approach at the library-plane height."""
        xy = np.asarray(geometry.centers_stage[well_idx], float)
        self._approach_at(xy, self._sample_height(geometry, xy), afm)

    def acquire_scan(self, condition, afm: AFM) -> RawScan:
        """One frame. 'dark' engages + calibrates KPFM then scans down; 'light' illuminates
        then scans up (reusing the dark-pass tune)."""
        if condition == "dark":
            # engage Z feedback at the current position (SimpleEngageMe; StartFB2 did NOT work)
            ae.write_spm('SimpleEngageMe("SimpleEngageMe")', connection=self.conn)
            time.sleep(_ENGAGE_SETTLE)
            self._set_illumination(0)
            # KPFM electrical calibration (once, on the dark pass): a force curve to find the
            # nap position, then the electrical tune + center phase.
            self.exp.execute('ElectricalSingleForce', wait=5)    # SingleForce_0 on ElectricPanel
            time.sleep(_FORCE_SETTLE)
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
        """HOPG reference: approach HOPG at its OWN height, ONE dark scan (HOPG is inert to light).

        Logged for offline Fermi-level reference; never fed to the GP. Uses the same approach
        core + dark KPFM sequence as a well, so the reference gets the identical electrical tune.
        """
        if geometry is None or geometry.hopg_coords is None:
            raise ValueError("HOPG reference requires geometry.hopg_coords")
        hopg = np.asarray(geometry.hopg_coords, float).reshape(-1, 2)[0]   # first HOPG point (xy)
        # HOPG sits at its OWN height; fall back to the library plane only if it is not set yet.
        height = (geometry.hopg_height_m if geometry.hopg_height_m is not None
                  else self._sample_height(geometry, hopg))
        self._approach_at(hopg, height, afm)                     # SampleHeight(hopg Z) -> move -> approach
        return self.acquire_scan("dark", afm)                    # engage -> force -> tune -> ScanDown -> read

    def read_stage_position(self) -> np.ndarray:
        """Actual stage xy (m) read from the controller - the source of truth for moves."""
        return self._read_stage()
