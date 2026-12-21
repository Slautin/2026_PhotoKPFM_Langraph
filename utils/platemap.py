"""Plate geometry from a photo: well centers -> coordinates in glass-mm.

Reliability idea: the plate's own 8x12 grid at a KNOWN pitch is the calibration
target. We detect the lattice, fit a homography from the ideal mm grid to the
detected pixels (which absorbs camera perspective + rotation + scale), then invert
it to read every well's real position in mm. No ruler or fiducial needed; the pitch
is the scale. Output is in PLATE (column-major A1,B1,...,H1,A2,...) index order,
matching composition_map / coord_array / the emulator.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import find_peaks


def _mask(img):
    """Drop mask: colored (high saturation) OR dark (low value) vs the light glass."""
    hsv = np.asarray(img.convert("HSV")).astype(float)
    S, V = hsv[..., 1], hsv[..., 2]
    m = (S > 45) | (V < 135)
    H, W = m.shape
    m[:int(0.04 * H)] = False; m[int(0.97 * H):] = False      # trim sleeve/edges
    m[:, :int(0.03 * W)] = False; m[:, int(0.98 * W):] = False
    return ndi.binary_opening(m, iterations=2)


def _axis_peaks(profile, n, min_sep):
    """The n strongest, well-separated peaks of a 1-D projection (grid columns/rows)."""
    k = max(5, int(min_sep) // 3)
    sm = np.convolve(profile, np.ones(k) / k, mode="same")
    pk, _ = find_peaks(sm, distance=int(min_sep), prominence=sm.max() * 0.05)
    return np.sort(pk[np.argsort(sm[pk])[-n:]])


def _fit_homography(src, dst):
    """Normalized DLT homography H such that dst ~ H @ src (both (N,2))."""
    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2) / (np.linalg.norm(p - c, axis=1).mean() + 1e-12)
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return (T @ np.c_[p, np.ones(len(p))].T).T[:, :2], T
    sn, Ts = norm(src); dn, Td = norm(dst)
    A = []
    for (x, y), (u, v) in zip(sn, dn):
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
    _, _, Vt = np.linalg.svd(np.array(A))
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def _apply(H, p):
    q = (H @ np.c_[p, np.ones(len(p))].T).T
    return q[:, :2] / q[:, 2:3]


def detect_well_coords(image_path, nrows=8, ncols=12, pitch_mm=9.0):
    """Photo -> (coords_mm (nrows*ncols, 2), info).

    coords_mm: well centers in mm, PLATE order (i -> row=i%nrows, col=i//nrows),
               origin at the BOTTOM-LEFT well (H1), x right, y up. To reference the
               glass bottom-left CORNER instead, add the plate margin (A1/H1 offset
               from the edge, ~14/11 mm on a standard plate, or a measured fiducial).
    """
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    m = _mask(img)

    cx = _axis_peaks(m.sum(0).astype(float), ncols, 0.06 * W)   # column x's
    ry = _axis_peaks(m.sum(1).astype(float), nrows, 0.07 * H)   # row y's
    if len(cx) != ncols or len(ry) != nrows:
        raise ValueError(f"grid detection found {len(cx)} cols / {len(ry)} rows "
                         f"(expected {ncols}/{nrows}); check lighting/crop")

    r_px = int(0.45 * min(np.diff(cx).min(), np.diff(ry).min()))
    px = np.zeros((nrows * ncols, 2))
    ideal = np.zeros((nrows * ncols, 2))
    for c in range(ncols):
        for r in range(nrows):
            i = c * nrows + r                                   # PLATE (column-major) index
            y0, x0 = int(ry[r]), int(cx[c])
            sub = m[max(0, y0 - r_px):y0 + r_px, max(0, x0 - r_px):x0 + r_px]
            if sub.any():
                dy, dx = ndi.center_of_mass(sub)
                px[i] = [x0 - r_px + dx, y0 - r_px + dy]
            else:
                px[i] = [x0, y0]
            ideal[i] = [c * pitch_mm, (nrows - 1 - r) * pitch_mm]   # bottom-left origin

    Hmm2px = _fit_homography(ideal, px)                        # self-calibration
    coords_mm = _apply(np.linalg.inv(Hmm2px), px)

    info = {"cx": cx, "ry": ry, "px": px, "ideal": ideal,
            "resid_mm": np.linalg.norm(coords_mm - ideal, axis=1), "r_px": r_px}
    return coords_mm, info


def detect_fiducials(img, hue=(135, 210), s_min=60, min_frac=2e-5):
    """Find the 2 purple left-edge fiducials; return (top_px, bottom_px) as (x, y)."""
    rgb = np.asarray(img).astype(float)
    hsv = np.asarray(img.convert("HSV")).astype(float)
    Hc, S = hsv[..., 0], hsv[..., 1]
    R, B = rgb[..., 0], rgb[..., 2]
    pm = (Hc > hue[0]) & (Hc < hue[1]) & (S > s_min) & (B > R) & (B > 90)   # purple, bluish
    pm = ndi.binary_opening(pm, iterations=2)
    lab, n = ndi.label(pm)
    sz = ndi.sum(np.ones_like(lab), lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sz) if s > min_frac * rgb.shape[0] * rgb.shape[1]]
    if len(keep) < 2:
        raise ValueError(f"found {len(keep)} fiducials, need 2 (check marker color/threshold)")
    keep = sorted(keep, key=lambda k: sz[k - 1])[-2:]                        # 2 largest
    cent = np.array([(c[1], c[0]) for c in ndi.center_of_mass(pm, lab, keep)])
    return cent[np.argsort(cent[:, 1])]                                     # [top, bottom]


def coords_in_fiducial_frame(image_path, nrows=8, ncols=12, pitch_mm=9.0):
    """Photo with 2 left-edge fiducials -> well coords (mm) in the GLASS frame:
    origin = BOTTOM fiducial, x to the right, y up along the left edge.

    Returns (coords_mm (N,2) in PLATE order, info). info['fiducial_sep_mm'] is a
    scale cross-check against your known physical marker spacing.
    """
    img = Image.open(image_path).convert("RGB")
    ftop, fbot = detect_fiducials(img)
    _, info = detect_well_coords(image_path, nrows, ncols, pitch_mm)
    px2mm = np.linalg.inv(_fit_homography(info["ideal"], info["px"]))
    well_mm = _apply(px2mm, info["px"])
    ftop_mm, fbot_mm = _apply(px2mm, np.array([ftop, fbot]))
    yhat = ftop_mm - fbot_mm; yhat = yhat / np.linalg.norm(yhat)            # up the edge
    xhat = np.array([yhat[1], -yhat[0]])                                    # right
    if np.dot(well_mm.mean(0) - fbot_mm, xhat) < 0:
        xhat = -xhat
    V = well_mm - fbot_mm
    coords = np.c_[V @ xhat, V @ yhat]
    info.update(fiducials_px=(ftop, fbot),
                fiducial_sep_mm=float(np.linalg.norm(ftop_mm - fbot_mm)))
    return coords, info
