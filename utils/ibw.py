"""Read one Asylum .ibw acquisition into (sp, topo, metadata) via aespm.

This is the single, pure reader the live run AND offline reconstruction both call,
so any statistic derived from a frame is reproducible from its raw file. Uses aespm's
igor2-based IBWData loader (no SciFiReaders / sidpy / dask stack).

CHANNEL SELECTION: do NOT trust aespm's IBWData.channels. When the Igor note has no
Channel{i}DataType fields (as on a nap-KPFM save set), aespm falls back to a hardcoded
guess [Height, Amplitude, Potential, Phase]. The real save order can be
[HeightRetrace, AmplitudeRetrace, PhaseRetrace, NapPotentialRetrace] - so aespm's
'Potential' lands on the PHASE column and the true potential is mislabelled 'Phase'.
The Igor wave's own column labels carry the real names, so we resolve channels from
those (by case-insensitive substring), never from aespm's guess.
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np

# channel spec: a substring of the real channel name (e.g. "Potential" matches
# "NapPotentialRetrace"), an exact name, or an int index into the data array.
ChannelSpec = Union[str, int]


def _true_labels(path: str) -> list[str]:
    """Channel names from the Igor wave's own column labels (the authoritative source).

    These align index-for-index with aespm's IBWData.data (both come from the same
    igor2 read of wData), so the label at position i names data[i]. Returns [] if the
    wave carries no column labels (e.g. a 1D scope/force wave).
    """
    from igor2 import binarywave as bw                 # lazy: keeps this module light

    w = bw.load(path)["wave"]
    labels = w.get("labels", [])
    col = labels[2] if len(labels) > 2 else []          # dim 2 = columns (channels)
    out = []
    for b in col:
        s = b.decode("latin-1", "replace") if isinstance(b, bytes) else str(b)
        if s:                                           # Igor prepends an empty dim label
            out.append(s)
    return out


def _match(labels: list[str], spec: ChannelSpec, prefer: tuple[str, ...] = ()) -> int:
    """Resolve a channel spec to an index into the (label-aligned) data array.

    int  -> used as-is. str -> exact label match, else case-insensitive SUBSTRING match
    (so 'Potential' finds 'NapPotentialRetrace'). On several substring hits, the label
    scoring highest on the `prefer` keywords wins (e.g. prefer 'Nap'/'Retrace').
    Raises ValueError when nothing matches.
    """
    if isinstance(spec, int):
        return spec
    if spec in labels:
        return labels.index(spec)
    s = spec.lower()
    hits = [i for i, lab in enumerate(labels) if s in lab.lower()]
    if not hits:
        raise ValueError(f"no channel matching {spec!r}; got {labels}")
    if len(hits) > 1 and prefer:
        hits.sort(key=lambda i: sum(k.lower() in labels[i].lower() for k in prefer), reverse=True)
    return hits[0]


def load_frame(
    path: str,
    sp_channel: ChannelSpec = "Potential",
    topo_channel: Optional[ChannelSpec] = "Height",
) -> tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Return (sp, topo, meta) for one .ibw image acquisition.

    sp   : surface-potential map (2D float). sp_channel is matched against the Igor
           column labels by substring, preferring a nap/retrace variant - so the default
           'Potential' resolves to 'NapPotentialRetrace' when present.
    topo : topography map (2D float) or None - 'Height' by default (prefers a retrace).
    meta : scan parameters parsed from the Igor note (ScanSize, ScanRate, NapMode, ...).

    Both channels are selectable by substring, exact name, or index; pass
    topo_channel=None to skip topo. Raises ValueError on a missing SP channel or a
    non-image (1D scope/force) wave, so a bad file can never be silently averaged into
    a bogus statistic.
    """
    import aespm.tools as ae_tools                     # lazy: keeps this module light

    d = ae_tools.load_ibw(path)
    data = np.asarray(d.data, dtype=float)
    if data.ndim == 2:                                  # single-channel wave -> add axis
        data = data[None]

    labels = _true_labels(path)
    n = data.shape[0]
    if len(labels) < n:                                 # keep indices valid if labels are short
        labels = labels + [f"ch{i}" for i in range(len(labels), n)]

    i_sp = _match(labels, sp_channel, prefer=("Nap", "Retrace"))
    sp = data[i_sp]
    if sp.ndim != 2:
        raise ValueError(
            f"{path}: SP channel {sp_channel!r} -> {labels[i_sp]!r} is not a 2D image (shape {sp.shape})")

    topo = None
    if topo_channel is not None:
        try:
            i_t = _match(labels, topo_channel, prefer=("Retrace",))
            t = data[i_t]
            topo = t if t.ndim == 2 else None
        except ValueError:
            topo = None                                 # topo absent -> fine (align='none')

    return sp, topo, dict(d.header)
