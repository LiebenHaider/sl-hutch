"""
mechanism_metrics_scout.py
==========================

Thin wrapper for models.scout_resblock.iResBlock. Freezes BOTH stochastic
modules for the duration of the measurement:
  - resb.gumbel_soft_layer  (adjacency; owned by iResBlock, not by f)
  - resb.trained_interv     (learned intervention mask, GumbelIntervWeight)
so the Jacobian is fixed across probes and the measured variance is the
Hutchinson-probe variance alone. Training itself is untouched.

Jacobian function: g = f(x, A) * m + f_i(x, A) * (1 - m).
Gradient variance is taken over resb.f and resb.f_i parameters (not
trained_interv, geom_p, lamb, var, mu).

`regime` is required: the index passed to trained_interv for the frozen
measurement (observational regime; see make_data's include_observational).
"""

import torch
from mechanism_core import run_mechanism_metrics


def _freeze(module, *call_args, **call_kwargs):
    with torch.no_grad():
        frozen = module(*call_args, **call_kwargs)
    orig = module.forward
    module.forward = lambda *a, **kw: frozen
    return frozen, orig


def mechanism_metrics(resb, x, regime, n_probes=128, K=None, probe="gaussian"):
    if K is None:
        assert resb.n_power_series is not None, (
            "resb.n_power_series is None (Russian roulette) -- not supported here.")
        K = resb.n_power_series

    bs = x.shape[0]
    regime_t = torch.as_tensor(regime, dtype=torch.long)   # forward calls regime.type(...)
    adj, orig_adj = _freeze(resb.gumbel_soft_layer, bs)
    mask, orig_mask = _freeze(resb.trained_interv, bs, regime=regime_t)

    def make_g(xr):
        f_x = resb.f(xr, adj)
        f_x_i = resb.f_i(xr, adj)
        return f_x * mask + f_x_i * (torch.ones_like(xr) - mask)

    params = ([p for p in resb.f.parameters() if p.requires_grad]
              + [p for p in resb.f_i.parameters() if p.requires_grad])
    try:
        return run_mechanism_metrics(make_g, x, params, K,
                                     n_probes=n_probes, probe=probe)
    finally:
        resb.gumbel_soft_layer.forward = orig_adj
        resb.trained_interv.forward = orig_mask