"""Build a Geometry from a plate photo + 2 fiducial stage touches.

The photo gives every well relative to the bottom fiducial (glass frame, mm); the
two fiducial STAGE coordinates give the glass->stage similarity. So one photo plus
two stage touches produces the full well layout in stage coordinates - no manual
per-well registration.
"""
from datetime import datetime

import numpy as np

from states.geometry import Geometry, GeometryProvenance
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
                   hopg_stage=None, hopg_height_m=None, height_cal=None,
                   nrows=8, ncols=12, pitch_mm=9.0):
    """Return a Geometry from a plate photo with 2 left-edge fiducials.

    image_path            : plate photo (2 purple fiducials on the left edge).
    fiducial_stage_coords : (2,2) stage xy touched at [bottom, top] fiducial.
    fiducial_spacing_mm   : measured marker spacing -> sets the absolute scale.
    hopg_stage            : optional HOPG stage xy.
    hopg_height_m         : optional HOPG sample height (m); its own Z, not the library plane.
    height_cal            : optional (M,3) [x,y,height] z-touch points.
    """
    coords, info = coords_in_fiducial_frame(image_path, nrows, ncols, pitch_mm)
    coords = coords * (fiducial_spacing_mm / info["fiducial_sep_mm"])    # lock scale to the known spacing

    glass_fid = np.array([[0.0, 0.0], [0.0, fiducial_spacing_mm]])       # bottom, top (glass frame)
    stage_fid = np.asarray(fiducial_stage_coords, float)                # bottom, top (stage frame)
    M, t = _similarity_two_point(glass_fid, stage_fid)
    centers_stage = coords @ M.T + t                                    # glass-mm -> stage

    resid = np.asarray(info.get("resid_mm", []), float)                 # detection quality (mm)
    prov = GeometryProvenance(
        photo_path=str(image_path),
        fiducial_spacing_mm=float(fiducial_spacing_mm),                 # measured (scale locked to this)
        fiducial_sep_detected_mm=float(info["fiducial_sep_mm"]),       # photo's own estimate (cross-check)
        lattice_resid_mm_mean=float(resid.mean()) if resid.size else None,
        lattice_resid_mm_max=float(resid.max()) if resid.size else None,
        nrows=nrows, ncols=ncols, pitch_mm=float(pitch_mm),
        built_at=datetime.now(),
    )

    return Geometry(
        coord_array=coords,                  # glass frame, mm, origin = bottom fiducial
        rep_points=stage_fid,                # the 2 fiducial stage anchors (N=2)
        rep_idx=None,
        centers_stage=centers_stage,         # stage frame (same units as the inputs)
        hopg_coords=(None if hopg_stage is None else np.asarray(hopg_stage, float)),
        hopg_height_m=hopg_height_m,         # HOPG's own Z (m); None until a z-touch is recorded
        height_cal=(None if height_cal is None else np.asarray(height_cal, float)),
        provenance=prov,
    )


def record_verification(geom, well_idx, actual_stage_xy):
    """Store the independent accuracy check (predicted vs actual) into geom.provenance.

    Drive the stage to a KNOWN well, read its real position, pass it here: records the
    Euclidean error (m) and which well, so the run record carries the one number that
    says how well the 2-fiducial alignment actually landed. Returns the error (m).
    """
    pred = np.asarray(geom.centers_stage[well_idx], float)
    err = float(np.linalg.norm(np.asarray(actual_stage_xy, float).ravel() - pred))
    if geom.provenance is None:
        geom.provenance = GeometryProvenance()
    geom.provenance.verify_well_idx = int(well_idx)
    geom.provenance.verify_error_m = err
    return err
