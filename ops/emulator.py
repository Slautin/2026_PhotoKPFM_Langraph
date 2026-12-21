"""Emulator instrument op: replay a stored .h5 run so the graph runs with NO hardware.

Option A (lookup by well): map well_idx -> stored (dark, light) frames. The BO
genuinely drives; setup restricts the candidate grid to `measured_wells` so it
only ever picks wells that have data. Satisfies the InstrumentOps protocol.
"""
import h5py
import numpy as np

from ops.base import RawScan


class EmulatorOps:
    def __init__(self, h5_path):
        # Load the stored run. idx[k] = well index measured at step k;
        # dark_data[k]/light_data[k] = that well's SP frames (no topo was ever saved).
        with h5py.File(h5_path, "r") as f:
            idx = np.array(f["idx"])
            dark = np.array(f["dark_data"])
            light = np.array(f["light_data"])
            self._coord = np.array(f["coord_array"])
            dfn = f["dark_fn"].asstr()[:] if "dark_fn" in f else [""] * len(idx)
            lfn = f["light_fn"].asstr()[:] if "light_fn" in f else [""] * len(idx)

        # well_idx -> (dark, light, filenames). First occurrence wins, so a well
        # measured twice (the resampling we found) replays deterministically.
        self._frames = {}
        for k, w in enumerate(idx):
            self._frames.setdefault(int(w), (dark[k], light[k], str(dfn[k]), str(lfn[k])))

        # setup uses this to restrict the GP candidate grid to wells that have data.
        self.measured_wells = sorted(self._frames)
        self._shape = next(iter(self._frames.values()))[0].shape  # frame size for synthetic refs
        self._current = None

    def move_and_approach(self, well_idx, afm, geometry):
        # No stage to move; just select the well. Fail loudly if we have no frame for it
        # (that's a config/grid-restriction bug, not a silent skip).
        w = int(well_idx)
        if w not in self._frames:
            raise KeyError(f"emulator has no stored frame for well {w}")
        self._current = w

    def acquire_scan(self, condition, afm):
        dark, light, dfn, lfn = self._frames[self._current]
        sp, fn = (dark, dfn) if condition == "dark" else (light, lfn)
        # Only the SP channel was stored -> topo=None; emulation uses processing.align='none'.
        return RawScan(sp=np.asarray(sp, dtype=float), topo=None, filename=fn, metadata={})

    def acquire_reference(self, afm, geometry):
        # No HOPG was recorded, so return a flat dark frame with deterministic tiny noise
        # (so FrameStats are finite). Marked EMU_REF; not real data. Inert: ref steps are
        # logged for calibration, never consumed by the GP.
        sp = np.random.default_rng(0).normal(0.0, 1e-3, size=self._shape)
        return RawScan(sp=sp, topo=None, filename="EMU_REF", metadata={"synthetic": True})

    def read_stage_position(self):
        # Stored sample-frame coord of the current well (there is no real stage).
        return self._coord[self._current] if self._current is not None else np.zeros(2)
