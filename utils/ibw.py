"""Read one Asylum .ibw acquisition into (sp, topo, metadata) via SciFiReaders.

This is the single, pure reader the live run AND offline reconstruction both call,
so any statistic derived from a frame is reproducible from its raw file.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

# NOTE: SciFiReaders is imported lazily inside load_frame (not at module top) so that
# importing this module - and anything that depends on it, e.g. ops.hardware for stage
# positioning - does NOT pull in the heavy SciFiReaders -> sidpy -> dask_ml -> pyarrow
# stack. That stack is only needed to decode scan pixels, and currently has a numpy-2
# version conflict in the venv; keeping it lazy lets positioning work regardless.


def load_frame(
    path: str,
    sp_channel: str = "NapPotentialRetrace",
    topo_channel: str = "HeightRetrace",
) -> tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Return (sp, topo, meta) for one .ibw image acquisition.

    sp   : surface-potential map (2D float, volts)   [channel `sp_channel`]
    topo : topography map (2D float, meters) or None  [channel `topo_channel`]
    meta : scan parameters from the Igor note (ScanSize, ScanRate, NapMode, ...).

    Raises ValueError on a non-image wave (e.g. a force curve like SKPM_0000),
    so a bad file can never be silently averaged into a bogus statistic.
    """
    import SciFiReaders as sr                          # lazy: see module-top note

    datasets = sr.IgorIBWReader(path).read()          # dict {key: sidpy.Dataset}
    by_title = {getattr(ds, "title", k): ds for k, ds in datasets.items()}

    if sp_channel not in by_title:
        raise ValueError(f"{path}: no '{sp_channel}' channel; got {list(by_title)}")
    sp = np.asarray(by_title[sp_channel], dtype=float)
    if sp.ndim != 2:
        raise ValueError(f"{path}: '{sp_channel}' is not a 2D image (shape {sp.shape})")

    topo = None
    if topo_channel in by_title:
        t = np.asarray(by_title[topo_channel], dtype=float)
        topo = t if t.ndim == 2 else None

    meta = dict(getattr(by_title[sp_channel], "original_metadata", {}) or {})
    return sp, topo, meta
