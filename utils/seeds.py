"""Resolve seed specs (composition dicts or well indices) to concrete well indices."""
import numpy as np


def resolve_seeds(seeds, composition_map, components):
    """seeds: list of int (index) or {component: percent}. Returns a list of well indices.

    composition_map : (n_wells, n_components) array.
    components      : names in composition_map column order, e.g. ["FA", "BDA", "PEA"].
    """
    cmap = np.asarray(composition_map, dtype=float)
    cmap = cmap / cmap.sum(axis=1, keepdims=True)        # rows -> fractions (robust to %/fraction)
    n_wells = len(cmap)
    out = []
    for s in seeds:
        if isinstance(s, dict):
            unknown = set(s) - set(components)
            if unknown:
                raise ValueError(f"unknown components {unknown}; expected {components}")
            vec = np.array([float(s.get(c, 0.0)) for c in components])   # missing component -> 0
            if vec.sum() <= 0:
                raise ValueError(f"seed composition {s} sums to 0")
            vec = vec / vec.sum()                                        # -> fractions
            out.append(int(np.argmin(np.linalg.norm(cmap - vec, axis=1))))   # nearest well
        else:                                                           # int index
            i = int(s)
            if not 0 <= i < n_wells:
                raise ValueError(f"seed index {i} out of range [0, {n_wells})")
            out.append(i)
    return out
