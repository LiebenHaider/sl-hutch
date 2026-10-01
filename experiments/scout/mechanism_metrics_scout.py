"""
mechanism_metrics_scout.py
===========================

mechanism_metrics adapted for models.scout_resblock.iResBlock (the
second-baseline model, soft interventions, learned intervention mask).

Differences from mechanism_metrics_fixed.py (the NODAGS version), all
driven by architecture differences confirmed against the actual code:

  - f and f_i both take (x, graph_adj) -- graph_adj is no longer sampled
    inside f, it's owned by iResBlock (resb.gumbel_soft_layer), so it
    must be frozen and passed in explicitly.
  - iResBlock also owns a SECOND stochastic module, resb.trained_interv
    (GumbelIntervWeight), which samples the intervention mask on every
    forward call. This is frozen too -- for the same reason graph_adj is
    frozen: mechanism_metrics measures Hutchinson-probe variance at a
    FIXED Jacobian, and an unfrozen intervention mask would make J itself
    jitter across probes, conflating two different sources of randomness.
    This mirrors real training (where trained_interv legitimately
    resamples every step) but that's deliberately not what this function
    measures -- training itself is untouched.
  - The combined mechanism is f_x*mask + f_x_i*(1-mask); both f and f_i
    have the same unconditional self-loop mask (gst-mlp), so Tr(J)=0
    structurally regardless of what the (possibly fractional, learned)
    intervention mask actually is.
  - Gradients are taken over BOTH resb.f.parameters() and
    resb.f_i.parameters() (both are "the mechanism" here), excluding
    resb.trained_interv, geom_p, lamb, var, mu (nuisance / unrelated to
    masking).

Regime handling: `regime` is a required argument here rather than
inferred, since the observational-regime index convention for this
dataset is still being confirmed during debugging. Pass whatever value
resb.trained_interv expects for the observational regime once known
(commonly 0, but verify against the actual Dataset/exp_id convention
before trusting results).

coeff_fn = lambda k: 1. (fixed truncation), same as confirmed for NODAGS
-- verify this still matches the new model's actual _logdetgrad training
branch before trusting numbers (same caveat as before: only holds if
n_power_series is passed as a fixed int, not None).
"""

import torch


def _frozen_adj(resb, bs):
    """Freeze resb.gumbel_soft_layer (lives on iResBlock here, NOT on f)."""
    with torch.no_grad():
        frozen = resb.gumbel_soft_layer(bs)
    orig = resb.gumbel_soft_layer.forward
    resb.gumbel_soft_layer.forward = lambda _b: frozen
    return orig


def _frozen_interv(resb, bs, regime):
    """Freeze resb.trained_interv (GumbelIntervWeight) at a fixed regime.

    GumbelIntervWeight.forward does `regime.type(torch.LongTensor)`, so it
    requires a tensor, not a bare int -- confirmed via traceback.
    """
    regime_t = torch.as_tensor(regime, dtype=torch.long)
    with torch.no_grad():
        frozen = resb.trained_interv(bs, regime=regime_t)
    orig = resb.trained_interv.forward
    resb.trained_interv.forward = lambda *a, **kw: frozen
    return orig


def mechanism_metrics(resb, x, regime, n_probes=128, K=None):
    """Exact traces, k=1 variance (value AND gradient), ratio, unbiasedness
    at a frozen observational J -- scout_resblock (dual f/f_i, learned
    intervention mask) version.

    regime: passed straight to resb.trained_interv(bs, regime=regime) to
        pick which regime's mask gets frozen. Confirm the right value
        during debugging (see module docstring).
    """
    if K is None:
        assert resb.n_power_series is not None, (
            "resb.n_power_series is None (Russian roulette mode) -- "
            "this mechanism_metrics only supports fixed-K truncation."
        )
        K = resb.n_power_series

    n = x.shape[1]
    bs = x.shape[0]
    orig_adj = _frozen_adj(resb, bs)
    orig_interv = _frozen_interv(resb, bs, regime)
    out = {}
    params = (
        [p for p in resb.f.parameters() if p.requires_grad]
        + [p for p in resb.f_i.parameters() if p.requires_grad]
    )

    regime_t = torch.as_tensor(regime, dtype=torch.long)

    def combined_g(xr):
        """f_x*mask + f_x_i*(1-mask), both frozen-adjacency, frozen-mask."""
        graph_adj = resb.gumbel_soft_layer(xr.shape[0])  # returns frozen value
        mask = resb.trained_interv(xr.shape[0], regime=regime_t)  # returns frozen value
        f_x = resb.f(xr, graph_adj)
        f_x_i = resb.f_i(xr, graph_adj)
        I = torch.ones_like(xr)
        return f_x * mask + f_x_i * (I - mask)

    try:
        # ---- exact J of the combined mechanism ----
        xr = x.clone().requires_grad_(True)
        g = combined_g(xr)
        J = torch.zeros(bs, n, n)
        for i in range(n):
            J[:, i, :] = torch.autograd.grad(g[:, i].sum(), xr, retain_graph=True)[0]
        J = J.detach()
        trJ = torch.diagonal(J, dim1=-2, dim2=-1).sum(-1).mean().item()
        J2 = torch.bmm(J, J)
        trJ2 = torch.diagonal(J2, dim1=-2, dim2=-1).sum(-1).mean().item()
        idx = torch.arange(n)
        Joff = J.clone()
        Joff[:, idx, idx] = 0
        lemma1 = (Joff ** 2 + Joff * Joff.transpose(-1, -2)).sum((-1, -2)).mean().item()

        coeff_fn = lambda k: 1.0  # verify against real training branch before trusting

        def rade():
            return (torch.randint(0, 2, x.shape).float() * 2 - 1)

        b_k1_val, b_with_val, b_wo_val = [], [], []
        n_with_val, n_wo_val = [], []
        b_with_grad, b_wo_grad = [], []
        n_with_grad, n_wo_grad = [], []

        for _ in range(n_probes):
            v = rade()

            # ---------- basic estimator: value AND gradient ----------
            xr = x.clone().requires_grad_(True)
            g = combined_g(xr)
            vjp = v
            terms = []
            for k in range(1, K + 1):
                vjp = torch.autograd.grad(g, xr, vjp, create_graph=True, retain_graph=True)[0]
                terms.append(torch.sum(v * vjp, 1))
            b_k1_val.append(terms[0].mean().item())

            S_with = sum(-1 / (k + 1) * terms[k] for k in range(K)).sum()
            S_wo = sum(-1 / (k + 1) * terms[k] for k in range(K) if k != 0).sum()
            b_with_val.append(S_with.item())
            b_wo_val.append(S_wo.item())

            g_with = torch.autograd.grad(S_with, params, retain_graph=True, allow_unused=True)
            g_wo = torch.autograd.grad(S_wo, params, retain_graph=False, allow_unused=True)
            b_with_grad.append(_flat(g_with, params))
            b_wo_grad.append(_flat(g_wo, params))

            # ---------- neumann estimator: value AND gradient ----------
            for seed_mask, acc_val, acc_grad in [
                (False, n_with_val, n_with_grad),
                (True, n_wo_val, n_wo_grad),
            ]:
                xr2 = x.clone().requires_grad_(True)
                g2 = combined_g(xr2)
                nv = torch.zeros_like(v) if seed_mask else v.clone()
                vjp2 = v
                with torch.no_grad():
                    for k in range(1, K + 1):
                        vjp2 = torch.autograd.grad(g2, xr2, vjp2, retain_graph=True)[0]
                        nv = nv + (-1) * coeff_fn(k) * vjp2
                vj = torch.autograd.grad(g2, xr2, nv, create_graph=True, retain_graph=True)[0]
                S = torch.sum(vj * v, 1).sum()
                acc_val.append(S.item())
                g_params = torch.autograd.grad(S, params, retain_graph=False, allow_unused=True)
                acc_grad.append(_flat(g_params, params))

        t = lambda a: torch.tensor(a)

        out["exact_TrJ"] = trJ
        out["exact_TrJ2"] = trJ2
        out["lemma1_var"] = lemma1 / bs

        out["k1_val_var"] = t(b_k1_val).var(unbiased=True).item()
        out["k1_mean"] = t(b_k1_val).mean().item()
        out["basic_val_ratio"] = (t(b_with_val).var() / (t(b_wo_val).var() + 1e-30)).item()
        out["neu_val_ratio"] = (t(n_with_val).var() / (t(n_wo_val).var() + 1e-30)).item()
        out["basic_shift"] = (t(b_with_val).mean() - t(b_wo_val).mean()).item()
        out["neu_shift"] = (t(n_with_val).mean() - t(n_wo_val).mean()).item()

        Gw_basic = torch.stack(b_with_grad)
        Gwo_basic = torch.stack(b_wo_grad)
        Gw_neu = torch.stack(n_with_grad)
        Gwo_neu = torch.stack(n_wo_grad)

        out["basic_grad_ratio"] = (_gradnorm_var(Gw_basic) / (_gradnorm_var(Gwo_basic) + 1e-30))
        out["neu_grad_ratio"] = (_gradnorm_var(Gw_neu) / (_gradnorm_var(Gwo_neu) + 1e-30))
        out["basic_grad_var_with"] = _gradnorm_var(Gw_basic)
        out["basic_grad_var_wo"] = _gradnorm_var(Gwo_basic)
        out["neu_grad_var_with"] = _gradnorm_var(Gw_neu)
        out["neu_grad_var_wo"] = _gradnorm_var(Gwo_neu)
        out["basic_grad_perdim_var_with"] = Gw_basic.var(dim=0, unbiased=True).mean().item()
        out["basic_grad_perdim_var_wo"] = Gwo_basic.var(dim=0, unbiased=True).mean().item()
        out["neu_grad_perdim_var_with"] = Gw_neu.var(dim=0, unbiased=True).mean().item()
        out["neu_grad_perdim_var_wo"] = Gwo_neu.var(dim=0, unbiased=True).mean().item()

    finally:
        resb.gumbel_soft_layer.forward = orig_adj
        resb.trained_interv.forward = orig_interv

    return out


def _flat(grads, params):
    return torch.cat([
        (g if g is not None else torch.zeros_like(p)).reshape(-1)
        for g, p in zip(grads, params)
    ])


def _gradnorm_var(G):
    norms = G.norm(dim=1)
    return norms.var(unbiased=True).item()