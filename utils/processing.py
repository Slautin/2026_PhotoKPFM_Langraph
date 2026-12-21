"""Compute one signed delta-SP from a dark/light KPFM pair (plan processing block).

delta-SP = center(d),  s_spatial = spread(d),  where d_i = SP_light,i - SP_dark,i
over the common valid area, after aligning light onto dark via topography.
"""
import numpy as np
from scipy.ndimage import shift as nd_shift

from states.well import DSP


def _topo_shift(ref, mov):
    """Integer (dy, dx) aligning `mov` onto `ref` via FFT cross-correlation."""
    a = np.nan_to_num(ref - np.nanmean(ref))
    b = np.nan_to_num(mov - np.nanmean(mov))
    corr = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
    dy, dx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    ny, nx = a.shape
    return (dy - ny if dy > ny // 2 else dy, dx - nx if dx > nx // 2 else dx)


def compute_dsp(dark_sp, light_sp, cfg, *, dark_topo=None, light_topo=None) -> DSP:
    """dark_sp/light_sp: SP maps (same grid). topo maps required when cfg.align='topography'."""
    dark_sp = np.asarray(dark_sp, dtype=float)
    light_sp = np.asarray(light_sp, dtype=float)

    if cfg.align == "topography":
        if dark_topo is None or light_topo is None:
            raise ValueError("topography alignment needs dark_topo and light_topo")
        dy, dx = _topo_shift(np.asarray(dark_topo, float), np.asarray(light_topo, float))
        light_sp = nd_shift(light_sp, (dy, dx), order=1, cval=np.nan, mode="constant")

    d = light_sp - dark_sp
    c = cfg.crop_border
    if c:
        d = d[c:-c, c:-c]
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("No overlapping valid pixels after alignment.")

    value = float(np.median(d)) if cfg.statistic == "median" else float(np.mean(d))
    if cfg.error == "spatial_iqr":
        sigma = float(np.subtract(*np.percentile(d, [75, 25])))
    else:
        sigma = float(np.std(d))
    return DSP(value=value, sigma=sigma, statistic=cfg.statistic)
