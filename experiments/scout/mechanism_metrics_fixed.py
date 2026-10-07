"""
mechanism_metrics_fixed.py  (NODAGS)
====================================

Thin wrapper: freezes the Gumbel adjacency (lives inside resb.f for NODAGS),
then calls mechanism_core.run_mechanism_metrics. Drop-in replacement for the
previous version; the call in nodags_int.py stays unchanged:
    mechanism_metrics(resb, xm, n_probes=n_probes)

K defaults to resb.n_power_series (fixed truncation; Russian roulette is not
supported). Gradient variance is taken over resb.f.parameters() only.
Probes are Gaussian by default, matching training.

NEW vs the previous version: returns the Var[X] / Var[Y] / Cov[X,Y]
decomposition at value and gradient level, the predictions from the
covariance theorem, identity checks and a Jacobian-drift check. Gradient
variance is now the trace of the gradient covariance, so absolute values
differ from earlier runs: regenerate all NODAGS mechanism numbers with this
version instead of mixing old and new.
"""

import torch
from mechanism_core import run_mechanism_metrics


def _frozen_adj(f, bs):
    with torch.no_grad():
        frozen = f.gumbel_soft_layer(bs)
    orig = f.gumbel_soft_layer.forward
    f.gumbel_soft_layer.forward = lambda _b: frozen
    return orig


def mechanism_metrics(resb, x, n_probes=128, K=None, probe="gaussian"):
    if K is None:
        assert resb.n_power_series is not None, (
            "resb.n_power_series is None (Russian roulette) -- not supported here.")
        K = resb.n_power_series
    f = resb.f
    orig = _frozen_adj(f, x.shape[0])
    params = [p for p in f.parameters() if p.requires_grad]
    try:
        return run_mechanism_metrics(lambda xr: f(xr), x, params, K,
                                     n_probes=n_probes, probe=probe)
    finally:
        f.gumbel_soft_layer.forward = orig