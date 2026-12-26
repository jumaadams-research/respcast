"""Bayesian hierarchical model (NumPyro / NUTS) that shares strength across states.

On x = log(1 + y) for the 52 jurisdictions over the last W weeks, weekly growth
d[s,t] = x[s,t] - x[s,t-1] follows

    d[s,t] = mu_s + phi_s (d[s,t-1] - mu_s) + lambda_s f_t + eps[s,t]
    f_t    ~ N(0, 1)                         common national growth shock
    eps    ~ StudentT(nu, 0, sigma_s)

with partial pooling of every state parameter toward a national mean:
    mu_s ~ N(m_mu, tau_mu), atanh(phi_s) ~ N(m_phi, tau_phi),
    log sigma_s ~ N(m_sig, tau_sig), lambda_s ~ HalfNormal-pooled.

Small, noisy states borrow the dynamics of the nation; large states keep their
own. Forecasts are joint posterior-predictive sample paths, so the national
forecast is the sum of state paths and is coherent by construction.
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")

import numpy as np
import pandas as pd

from .common import H, clean, finalize, samples_to_quantiles

W = 20
_MCMC = None


def _model(d, h_future=0):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    S, T = d.shape
    m_mu = numpyro.sample("m_mu", dist.Normal(0, 0.05))
    tau_mu = numpyro.sample("tau_mu", dist.HalfNormal(0.05))
    m_phi = numpyro.sample("m_phi", dist.Normal(0.5, 0.5))
    tau_phi = numpyro.sample("tau_phi", dist.HalfNormal(0.3))
    m_sig = numpyro.sample("m_sig", dist.Normal(-1.5, 0.7))
    tau_sig = numpyro.sample("tau_sig", dist.HalfNormal(0.5))
    m_lam = numpyro.sample("m_lam", dist.HalfNormal(0.1))
    nu = numpyro.sample("nu", dist.Gamma(4, 0.5))
    with numpyro.plate("s", S):
        mu = numpyro.sample("mu", dist.Normal(m_mu, tau_mu))
        phi = jnp.tanh(numpyro.sample("zphi", dist.Normal(m_phi, tau_phi)))
        sig = jnp.exp(numpyro.sample("lsig", dist.Normal(m_sig, tau_sig)))
        lam = numpyro.sample("lam", dist.HalfNormal(m_lam + 1e-3))
    with numpyro.plate("t", T - 1):
        f = numpyro.sample("f", dist.Normal(0, 1))
    pred = mu[:, None] + phi[:, None] * (d[:, :-1] - mu[:, None]) + lam[:, None] * f[None, :]
    numpyro.sample("obs", dist.StudentT(nu, pred, sig[:, None]), obs=d[:, 1:])


def bayes(w: pd.DataFrame, rng: np.random.Generator, return_samples=False, **_):
    import jax
    from numpyro.infer import MCMC, NUTS
    w = clean(w)
    states = [c for c in w.columns if c != "US"]
    x = np.log1p(w[states].values[-(W + 1):].T)           # (S, W+1)
    d = np.diff(x, axis=1)                                 # (S, W)
    global _MCMC
    if _MCMC is None:          # reuse the compiled sampler: shapes are fixed (52 x W)
        _MCMC = MCMC(NUTS(_model, target_accept_prob=0.9), num_warmup=250, num_samples=300,
                     num_chains=1, progress_bar=False, jit_model_args=True)
    mcmc = _MCMC
    mcmc.run(jax.random.PRNGKey(int(rng.integers(1e9))), d=d)
    p = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    n = len(p["nu"])
    phi = np.tanh(p["zphi"]); sig = np.exp(p["lsig"]); mu = p["mu"]; lam = p["lam"]
    S = len(states)
    reps = 5                                                # 2000 paths
    paths = np.zeros((n * reps, S, H))
    for r in range(reps):
        dprev = np.repeat(d[None, :, -1], n, 0)
        xl = np.repeat(x[None, :, -1], n, 0)
        for h in range(H):
            f = rng.standard_normal((n, 1))
            eps = sig * rng.standard_t(p["nu"][:, None], size=(n, S))
            dn = mu + phi * (dprev - mu) + lam * f + eps
            xl = xl + dn
            paths[r * n:(r + 1) * n, :, h] = np.expm1(xl)
            dprev = dn
    paths = np.clip(paths, 0, None)
    cap = np.expm1(x.max(1) + 2.5)                          # guard against explosive draws
    paths = np.minimum(paths, cap[None, :, None])
    nat = paths.sum(1, keepdims=True)
    allp = np.concatenate([paths, nat], 1)                   # (n, S+1, H)
    cols = states + ["US"]
    qs = samples_to_quantiles(allp)
    order = [cols.index(c) for c in w.columns]
    qs = qs[order]
    if return_samples:
        return finalize(qs), allp[:, order, :]
    return finalize(qs)
