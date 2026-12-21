"""Marginalized photo-KPFM GP (adopted from photo_kpfm_gp.py).

Bayesian GP that marginalizes over (lengthscale, total scale, noise fraction) by
QUADRATURE, driven by the priors in states.gp.GPConfig. Isotropic Matern kernel;
a ConstantKernel marginalizes an unknown constant offset. Operates on the 2-D
composition coordinates (X_gp) directly.

`fit_gp` returns ONLY the posterior (the model's output); the acquisition policy
lives in `select_next` so the GP stays a pure predictor.
"""
import numpy as np
import torch
import gpytorch as gp
from scipy.special import roots_hermitenorm, roots_jacobi, logsumexp
from scipy.spatial.distance import cdist


class PhotoGP(gp.models.ExactGP):
    """Conditional GP, batched over fixed hyperparameter values.

    The marginalized constant offset is added directly in forward (baseline_var
    on every covariance entry) rather than via ConstantKernel, which does not
    batch-broadcast against unbatched inputs in gpytorch 1.12.
    """

    def __init__(self, train_x, train_y, likelihood, batch, nu, baseline_var):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gp.means.ZeroMean(batch_shape=batch)
        self.signal_kernel = gp.kernels.ScaleKernel(
            gp.kernels.MaternKernel(nu=nu, batch_shape=batch), batch_shape=batch)
        self.baseline_var = float(baseline_var)

    def forward(self, x):
        mean = self.mean_module(x)
        cov = self.signal_kernel(x).to_dense() + self.baseline_var   # constant offset on all entries
        # jitter: query blocks carry no likelihood noise -> large-lengthscale nodes go
        # singular without it. 1e-6 (scaled units); posterior identical vs 1e-4.
        cov = cov + 1e-6 * torch.eye(cov.shape[-1], dtype=cov.dtype, device=cov.device)
        return gp.distributions.MultivariateNormal(mean, cov)


def build_prior_grid(gp_cfg):
    """Quadrature nodes + log-weights over (lengthscale, total scale, noise fraction).

    lognormal -> Gauss-Hermite (center * exp(log_sd * z));
    beta(a, b) for the noise fraction -> Gauss-Jacobi on [0, 1] (Jacobi(b-1, a-1)).
    """
    o = gp_cfg.order
    ls, ss, nf = gp_cfg.lengthscale, gp_cfg.signal_scale, gp_cfg.noise_fraction
    z, wz = roots_hermitenorm(o)
    r, wr = roots_jacobi(o, nf.beta - 1, nf.alpha - 1)
    ell, tau, rho = [v.ravel() for v in np.meshgrid(
        ls.center * np.exp(ls.log_sd * z),
        ss.center * np.exp(ss.log_sd * z),
        (r + 1) / 2, indexing="ij")]
    logz, logr = np.log(wz / wz.sum()), np.log(wr / wr.sum())
    logw = (logz[:, None, None] + logz[None, :, None] + logr[None, None, :]).ravel()
    return ell, tau, rho, logw


def make_model(x, y, ell, sf2, sn2, baseline_var, nu):
    batch = torch.Size([len(ell)])
    likelihood = gp.likelihoods.GaussianLikelihood(
        batch_shape=batch, noise_constraint=gp.constraints.Positive())
    model = PhotoGP(x, y, likelihood, batch, nu, baseline_var).double()
    model.signal_kernel.base_kernel.lengthscale = torch.as_tensor(ell)[:, None, None]
    model.signal_kernel.outputscale = torch.as_tensor(sf2)
    likelihood.noise = torch.as_tensor(sn2 + 1e-9)[:, None]   # scaled jitter, not physical noise
    return model, likelihood


@torch.no_grad()
def _fit_xy(train_xy, y_mV, candidate_xy, gp_cfg, seed_scale_mV, batch_size=128):
    """Posterior by quadrature marginalization: return mean, latent SD, new-measurement SD (mV).

    Manual on purpose: no gpytorch/botorch API marginalizes hyperparameters by
    quadrature. Each grid node is a cheap gpytorch GP; we weight the per-node
    posteriors by prior x likelihood and accumulate the mixture moments.
    """
    x = torch.as_tensor(train_xy, dtype=torch.float64)
    yp = np.asarray(y_mV, dtype=float)
    if not np.isfinite(seed_scale_mV) or seed_scale_mV <= 0:
        raise ValueError("Use a positive, fixed scale (e.g. from the seeds).")
    if yp.shape != (len(x),) or not np.isfinite(yp).all():
        raise ValueError("Supply one finite, signed delta-SP per training point.")
    y = torch.as_tensor(yp / seed_scale_mV)
    query = torch.as_tensor(candidate_xy, dtype=torch.float64)
    bvar = (gp_cfg.baseline_offset_sd_mV / seed_scale_mV) ** 2
    nu = float(gp_cfg.nu)
    ell, tau, rho, log_prior = build_prior_grid(gp_cfg)
    sf2, sn2 = tau ** 2 * (1 - rho), tau ** 2 * rho
    log_likelihood = np.empty(len(ell))
    with gp.settings.fast_computations(covar_root_decomposition=False, log_prob=False, solves=False):
        for s in range(0, len(ell), batch_size):
            sl = slice(s, s + batch_size)
            model, likelihood = make_model(x, y, ell[sl], sf2[sl], sn2[sl], bvar, nu)
            log_likelihood[sl] = likelihood(model(x)).log_prob(y).numpy()
        logw = log_prior + log_likelihood               # posterior ~ prior x likelihood
        w = np.exp(logw - logsumexp(logw))              # posterior weights over the grid
        keep = np.flatnonzero(w > 1e-10)
        mass = w[keep].sum()
        assert mass > 0.999999
        m1 = np.zeros(len(query))
        m2 = np.zeros(len(query))
        for s in range(0, len(keep), batch_size):
            ids = keep[s:s + batch_size]
            model, likelihood = make_model(x, y, ell[ids], sf2[ids], sn2[ids], bvar, nu)
            model.eval()
            likelihood.eval()
            weights = (w[ids] / mass)[:, None]
            for q0 in range(0, len(query), 256):
                qs = slice(q0, q0 + 256)
                latent = model(query[qs, None, None, :])
                means = latent.mean.squeeze(-1).mT.numpy()
                variances = latent.variance.squeeze(-1).mT.numpy()
                m1[qs] += np.sum(weights * means, axis=0)
                m2[qs] += np.sum(weights * (variances + means ** 2), axis=0)
    v = np.maximum(0.0, m2 - m1 ** 2)

    # posterior-weighted hyperparameters (mean +/- SD over the quadrature grid):
    # they shift and tighten as data pins the model down -> trackable during a scan.
    def _wm(vals):
        m = float(w @ vals)
        return m, float(np.sqrt(max(0.0, w @ (vals - m) ** 2)))
    ell_m, ell_s = _wm(ell); tau_m, tau_s = _wm(tau); rho_m, rho_s = _wm(rho)
    hyper = {
        "lengthscale": ell_m, "lengthscale_sd": ell_s,                       # composition-space
        "signal_scale_mV": tau_m * seed_scale_mV, "signal_scale_sd_mV": tau_s * seed_scale_mV,
        "noise_fraction": rho_m, "noise_fraction_sd": rho_s,                 # 0..1
    }
    return (m1 * seed_scale_mV, np.sqrt(v) * seed_scale_mV,
            np.sqrt(v + w @ sn2) * seed_scale_mV, hyper)


def fit_gp(train_xy, dsp_mV, candidate_xy, gp_cfg, *, seed_scale_mV=None, n_seed=4):
    """Posterior ONLY: predict signed delta-SP over the candidate grid.

    train_xy, candidate_xy : (n, d) composition coordinates (X_gp).
    dsp_mV                 : one signed delta-SP (mV) per training point, in measurement order.
    gp_cfg                 : states.gp.GPConfig (priors, order, offset, seed_scale).
    seed_scale_mV          : fixed y-scale; else gp_cfg.seed_scale_mV; else SD of first n_seed.

    Returns mean_mV, latent_sd_mV, new_measurement_sd_mV, seed_scale_mV.
    Acquisition (next well) is a separate concern -> select_next().
    """
    x = np.asarray(train_xy, dtype=float)
    query = np.asarray(candidate_xy, dtype=float)
    y = np.asarray(dsp_mV, dtype=float)
    if len(x) < n_seed or y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError(f"Supply at least {n_seed} wells and one finite delta-SP per well.")
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    if np.any(d <= 1e-9):
        raise ValueError("Distinct training recipes required (no duplicate wells in the fit).")
    if seed_scale_mV is None:
        seed_scale_mV = gp_cfg.seed_scale_mV
    if seed_scale_mV is None:
        seed_scale_mV = float(np.std(y[:n_seed], ddof=1))
    if not np.isfinite(seed_scale_mV) or seed_scale_mV <= 0:
        raise ValueError("Zero seed spread: set gp.seed_scale_mV in the config.")
    mean, latent, observed, hyper = _fit_xy(x, y, query, gp_cfg, seed_scale_mV)
    return {
        "mean_mV": mean,
        "latent_sd_mV": latent,
        "new_measurement_sd_mV": observed,
        "seed_scale_mV": seed_scale_mV,
        "hyperparams": hyper,
    }


def select_next(latent_sd, measured_idx, allow_resampling=False):
    """Acquisition policy (MU): most-uncertain candidate, excluding measured wells."""
    scores = np.asarray(latent_sd, dtype=float).copy()
    if not allow_resampling and len(measured_idx):
        scores[np.asarray(measured_idx, dtype=int)] = -np.inf
    return int(np.argmax(scores))
