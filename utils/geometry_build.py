"""Build a Geometry from a plate photo + 2 fiducial stage touches.

The photo gives every well relative to the bottom fiducial (glass frame, mm); the
two fiducial STAGE coordinates give the glass->stage similarity. So one photo plus
two stage touches produces the full well layout in stage coordinates - no manual
per-well registration.
"""
import numpy as np

from states.geometry import Geometry
from utils.platemap import coords_in_fiducial_frame


def _similarity_two_point(gs, gd):
    """Exact similarity (scale+rotation+translation) mapping source pair gs -> dest pair gd.
    Returns (M (2x2), t (2,)) such that  dest = M @ src + t."""
    (s0, s1), (d0, d1) = gs, gd
    ds, dd = s1 - s0, d1 - d0
    scale = np.linalg.norm(dd) / np.linalg.norm(ds)
    ang = np.arctan2(dd[1], dd[0]) - np.arctan2(ds[1], ds[0])
    c, s = np.cos(ang), np.sin(ang)
    M = scale * np.array([[c, -s], [s, c]])
    return M, d0 - M @ s0


def build_geometry(image_path, fiducial_stage_coords, *, fiducial_spacing_mm=80.0,
                   hopg_stage=None, height_cal=None, nrows=8, ncols=12, pitch_mm=9.0):
    """Return a Geometry from a plate photo with 2 left-edge fiducials.

    image_path            : plate photo (2 purple fiducials on the left edge).
    fiducial_stage_coords : (2,2) stage xy touched at [bottom, top] fiducial.
    fiducial_spacing_mm   : measured marker spacing -> sets the absolute scale.
    hopg_stage            : optional HOPG stage xy.
    height_cal            : optional (M,3) [x,y,height] z-touch points.
    """
    coords, info = coords_in_fiducial_frame(image_path, nrows, ncols, pitch_mm)
    coords = coords * (fiducial_spacing_mm / info["fiducial_sep_mm"])    # lock scale to the known spacing

    glass_fid = np.array([[0.0, 0.0], [0.0, fiducial_spacing_mm]])       # bottom, top (glass frame)
    stage_fid = np.asarray(fiducial_stage_coords, float)                # bottom, top (stage frame)
    M, t = _similarity_two_point(glass_fid, stage_fid)
    centers_stage = coords @ M.T + t                                    # glass-mm -> stage

    return Geometry(
        coord_array=coords,                  # glass frame, mm, origin = bottom fiducial
        rep_points=stage_fid,                # the 2 fiducial stage anchors (N=2)
        rep_idx=None,
        centers_stage=centers_stage,         # stage frame (same units as the inputs)
        hopg_coords=(None if hopg_stage is None else np.asarray(hopg_stage, float)),
        height_cal=(None if height_cal is None else np.asarray(height_cal, float)),
    )
