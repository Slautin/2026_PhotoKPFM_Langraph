"""Result plots for the photoKPFM run. Each returns a matplotlib Figure.

Reads straight from the run state (the log already holds everything), so no extra
instrumentation is needed. Use in the notebook after a run, or live during one.
"""
import matplotlib.pyplot as plt
import numpy as np


def _g(state, k, default=None):
    if isinstance(state, dict):
        return state.get(k, default)
    return getattr(state, k, default)


def plate_dsp_map(state, nrows=8, ncols=12):
    """8x12 heatmap of measured ΔSP (mV); blank = not yet measured."""
    grid = np.full((nrows, ncols), np.nan)
    for s in _g(state, "steps", []):
        if s.well is not None:
            i = s.well.well_idx
            grid[i % nrows, i // nrows] = s.well.dsp.value * 1000
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(grid, cmap="viridis")
    ax.set_xticks(range(ncols)); ax.set_xticklabels(range(1, ncols + 1))
    ax.set_yticks(range(nrows)); ax.set_yticklabels(list("ABCDEFGH")[:nrows])
    for i in range(nrows):
        for j in range(ncols):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=7, color="w")
    fig.colorbar(im, label="ΔSP (mV)"); ax.set_title("Measured ΔSP by well")
    fig.tight_layout(); return fig


def gp_reconstruction(state):
    """GP posterior mean + uncertainty over the whole composition grid (final result)."""
    X = np.asarray(_g(state, "composition").X_gp)
    result = _g(state, "result")
    if result is None:
        raise ValueError("no final result in state (run hasn't finalized)")
    mean = np.asarray(result.mean); sd = np.sqrt(np.asarray(result.var))
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, val, ttl in [(axs[0], mean, "GP posterior mean ΔSP (mV)"),
                         (axs[1], sd, "GP uncertainty, SD (mV)")]:
        sc = ax.scatter(X[:, 0], X[:, 1], c=val, s=80, cmap="viridis", edgecolors="k", lw=0.3)
        fig.colorbar(sc, ax=ax); ax.set_title(ttl); ax.set_aspect("equal"); ax.axis("off")
    mi = list(result.measured_idx)
    axs[0].scatter(X[mi, 0], X[mi, 1], facecolors="none", edgecolors="red", s=150, lw=1.5, label="measured")
    axs[0].legend(loc="upper right")
    fig.tight_layout(); return fig


def acquisition_path(state):
    """The order the run visited wells (seeds + BO), on the composition simplex."""
    X = np.asarray(_g(state, "composition").X_gp)
    order = [s.well.well_idx for s in _g(state, "steps", []) if s.well is not None]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(X[:, 0], X[:, 1], c="lightgray", s=40)
    pts = X[order]
    ax.plot(pts[:, 0], pts[:, 1], "-o", color="crimson", ms=7)
    for k, (x, y) in enumerate(pts):
        ax.text(x, y, str(k), fontsize=8, ha="center", va="center")
    ax.set_title("Acquisition order (0 = first)"); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); return fig


def _bo_series(state):
    """(step numbers, list of BO snapshots) for the executed bo steps, in order."""
    nums = [s.number for s in _g(state, "steps", []) if s.bo is not None]
    bos = [s.bo for s in _g(state, "steps", []) if s.bo is not None]
    return nums, bos


def _latest_posterior(state):
    """Most recent GP posterior (mean, sd) over the grid: final result if present, else last BO."""
    result = _g(state, "result")
    if result is not None:
        return np.asarray(result.mean), np.sqrt(np.asarray(result.var))
    _, bos = _bo_series(state)
    if bos:
        return np.asarray(bos[-1].mean), np.sqrt(np.asarray(bos[-1].var))
    return None, None


def _draw_hyper(ax, nums, bos, key, title):
    m = np.array([b.hyperparams.get(key, np.nan) for b in bos])
    sd = np.array([b.hyperparams.get(key + "_sd", 0.0) for b in bos])
    ax.plot(nums, m, "-o", color="C0", ms=4)
    ax.fill_between(nums, m - sd, m + sd, alpha=0.2, color="C0")
    ax.set_xlabel("step"); ax.set_title(title, fontsize=10)


def hyperparameter_evolution(state):
    """How the posterior-weighted GP hyperparameters change over the BO steps (+/- SD)."""
    nums, bos = _bo_series(state)
    if not bos:
        raise ValueError("no BO steps yet")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    _draw_hyper(axs[0], nums, bos, "lengthscale", "Lengthscale (composition)")
    _draw_hyper(axs[1], nums, bos, "signal_scale_mV", "Signal scale (mV)")
    _draw_hyper(axs[2], nums, bos, "noise_fraction", "Noise fraction")
    fig.suptitle("GP hyperparameters during the scan"); fig.tight_layout()
    return fig


def live_dashboard(state, nrows=8, ncols=12):
    """One figure for real-time monitoring: plate map, current GP posterior, hyperparameters."""
    X = np.asarray(_g(state, "composition").X_gp)
    nums, bos = _bo_series(state)
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1])

    # plate ΔSP map (measured so far)
    axp = fig.add_subplot(gs[0, 0])
    grid = np.full((nrows, ncols), np.nan)
    for s in _g(state, "steps", []):
        if s.well is not None:
            i = s.well.well_idx; grid[i % nrows, i // nrows] = s.well.dsp.value * 1000
    im = axp.imshow(grid, cmap="viridis")
    axp.set_xticks(range(ncols)); axp.set_xticklabels(range(1, ncols + 1), fontsize=7)
    axp.set_yticks(range(nrows)); axp.set_yticklabels(list("ABCDEFGH")[:nrows], fontsize=7)
    fig.colorbar(im, ax=axp, label="ΔSP (mV)"); axp.set_title("Measured ΔSP")

    # current GP posterior mean over the composition grid
    axg = fig.add_subplot(gs[0, 1:])
    mean, _sd = _latest_posterior(state)
    if mean is not None:
        sc = axg.scatter(X[:, 0], X[:, 1], c=mean, s=70, cmap="viridis", edgecolors="k", lw=0.3)
        fig.colorbar(sc, ax=axg, label="ΔSP (mV)")
        meas = [s.well.well_idx for s in _g(state, "steps", []) if s.well is not None]
        axg.scatter(X[meas, 0], X[meas, 1], facecolors="none", edgecolors="red", s=120, lw=1.3)
    axg.set_aspect("equal"); axg.axis("off"); axg.set_title("GP posterior mean (red = measured)")

    # hyperparameter trends
    titles = [("lengthscale", "Lengthscale"), ("signal_scale_mV", "Signal scale (mV)"),
              ("noise_fraction", "Noise fraction")]
    for j, (key, ttl) in enumerate(titles):
        ax = fig.add_subplot(gs[1, j])
        if bos:
            _draw_hyper(ax, nums, bos, key, ttl)
        else:
            ax.set_title(ttl, fontsize=10); ax.text(0.5, 0.5, "collecting seeds…", ha="center", transform=ax.transAxes)
    fig.suptitle(f"photoKPFM — {len([s for s in _g(state,'steps',[]) if s.well])} wells measured", fontsize=13)
    fig.tight_layout()
    return fig
