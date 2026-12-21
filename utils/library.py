"""Build composition_map + X_gp from a plate spec (step, total, start anchor).

The step sets the lattice spacing; `start` anchors WHERE the lattice sits
(e.g. [0, 0, 100] hits the corners, [2, 0, 98] is offset). One anchor + step
reconstructs the whole composition grid.
"""
import numpy as np


def _ternary_lattice(step, total, start):
    """Ternary compositions (%) in PLATE (column-major) order.

    Components are listed in plate FILL order: component 0 is the apex (pure at the
    `start` corner) and decreases by `step` each level; within a level component 1
    goes high->low and component 2 takes the remainder. This reproduces the physical
    A1,B1,...,H1,A2,... deposition exactly, so well index == physical well index
    (== h5 / coord_array / emulator index). Returns fractions (rows sum to 1).
    """
    comps = []
    n = total // step
    for k in range(n + 1):                 # level: apex = total - step*k  (column-major)
        apex = total - step * k
        rem = step * k
        s = rem
        while s >= 0:                      # component 1: high -> low within the level
            comps.append([apex, s, rem - s])
            s -= step
    return np.array(comps, dtype=float) / total          # -> fractions


def _binary_lattice(step, total, start):
    ra = start[0] % step
    a = np.arange(ra, total + 1, step)
    return np.c_[a, total - a] / total


def _barycentric_to_cartesian(frac):
    """(c0, c1, c2) fractions -> 2D simplex coords (notebook convention)."""
    c0, c1, c2 = frac[:, 0], frac[:, 1], frac[:, 2]
    return np.c_[c2 + 0.5 * c0, np.sqrt(3) / 2 * c0]


def build_library(lib_type, components, plate):
    """Return (composition_map (n,k) fractions, X_gp (n,d)) from a plate spec."""
    step, total = plate["step"], plate["total"]
    start = plate.get("start")
    if lib_type == "ternary":
        if len(components) != 3:
            raise ValueError("ternary library needs 3 components")
        if start is None:
            start = [total, 0, 0]
        cmap = _ternary_lattice(step, total, start)
        return cmap, _barycentric_to_cartesian(cmap)
    if lib_type == "binary":
        if len(components) != 2:
            raise ValueError("binary library needs 2 components")
        if start is None:
            start = [0, total]
        cmap = _binary_lattice(step, total, start)
        return cmap, cmap[:, :1]                          # X_gp = first-component fraction (1D)
    raise ValueError(f"unknown lib_type {lib_type!r}")
