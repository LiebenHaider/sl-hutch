"""
mechanism_metrics_fixed.py
===========================

Fixes reviewer-1 point 3 (Figure 3c): the original `mechanism_metrics`
computed Var(scalar estimator value) at a frozen, detached J and
reported it as "gradient variance". This version reports BOTH,
under separate, unambiguous keys:

    - *_val_var   : variance of the scalar estimator VALUE across probes
                    (the old behaviour — kept, but clearly labeled)
    - *_grad_var  : variance of the actual PARAMETER GRADIENT across
                    probes (the quantity Figure 3c *should* be showing)

coeff_fn = lambda k: 1. is kept as-is: confirmed to match the real
`iResBlock._logdetgrad` fixed-truncation branch (I - f convention,
non-alternating series), not a placeholder bug.

Gradient variance is summarized as Var(||g||) across probes (variance
of the gradient-vector norm), which is the standard scalar summary for
"how much does the stochastic gradient jitter". Per-parameter variance
is also returned (mean over parameter dimensions) as a cross-check.
"""

import torch


def _frozen_adj(f, bs):
    """Freeze one Gumbel sample so J is coherent across probes. Returns
    the original forward fn to restore afterward."""
    with torch.no_grad():
        frozen = f.gumbel_soft_layer(bs)
    orig = f.gumbel_soft_layer.forward
    f.gumbel_soft_layer.forward = lambda _b: frozen
    return orig


def mechanism_metrics(resb, x, n_probes=128, K=None):
    """Exact traces, k=1 variance (value AND gradient), ratio, unbiasedness
    at a frozen observational J.

    K defaults to resb.n_power_series (the fixed truncation actually used
    in training), so this can never silently drift out of sync with the
    real block. Only resb.n_power_series being a fixed int is supported
    here (Russian roulette / n_power_series=None is a different estimator
    and would need separate handling -- confirmed not used in the runs
    this function is meant to check).

    Gradients are taken w.r.t. resb.f.parameters() only (the mechanism
    network), matching nodags_gradcheck.py's estimator_grad -- NOT
    resb.parameters(), which would also include iResBlock-level nuisance
    parameters (geom_p, lamb, var) unrelated to the masking question.
    """
    if K is None:
        assert resb.n_power_series is not None, (
            "resb.n_power_series is None (Russian roulette mode) -- "
            "this mechanism_metrics only supports fixed-K truncation. "
            "Pass K explicitly if you really want a fixed-K probe here "
            "on a Russian-roulette-configured resb."
        )
        K = resb.n_power_series

    f = resb.f
    n = x.shape[1]
    bs = x.shape[0]
    orig = _frozen_adj(f, bs)
    out = {}
    params = [p for p in resb.f.parameters() if p.requires_grad]

    try:
        # ---- exact J (unchanged) ----
        xr = x.clone().requires_grad_(True)
        g = f(xr)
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

        coeff_fn = lambda k: 1.0  # confirmed: matches real iResBlock training coefficient

        def rade():
            return (torch.randint(0, 2, x.shape).float() * 2 - 1)

        # scalar-VALUE traces across probes (existing quantity, relabeled)
        b_k1_val, b_with_val, b_wo_val = [], [], []
        n_with_val, n_wo_val = [], []

        # PARAMETER-GRADIENT vectors across probes (new)
        b_with_grad, b_wo_grad = [], []
        n_with_grad, n_wo_grad = [], []

        for _ in range(n_probes):
            v = rade()

            # ---------- basic estimator: value AND gradient ----------
            xr = x.clone().requires_grad_(True)
            g = f(xr)
            vjp = v
            terms = []
            for k in range(1, K + 1):
                vjp = torch.autograd.grad(g, xr, vjp, create_graph=True, retain_graph=True)[0]
                terms.append(torch.sum(v * vjp, 1))  # keep as tensor (batch,), graph-connected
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
                g2 = f(xr2)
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

        # --- value-level variance (old quantity, now explicitly labeled) ---
        out["k1_val_var"] = t(b_k1_val).var(unbiased=True).item()
        out["k1_mean"] = t(b_k1_val).mean().item()
        out["basic_val_ratio"] = (t(b_with_val).var() / (t(b_wo_val).var() + 1e-30)).item()
        out["neu_val_ratio"] = (t(n_with_val).var() / (t(n_wo_val).var() + 1e-30)).item()
        out["basic_shift"] = (t(b_with_val).mean() - t(b_wo_val).mean()).item()
        out["neu_shift"] = (t(n_with_val).mean() - t(n_wo_val).mean()).item()

        # --- gradient-level variance (new: the quantity Fig 3c should show) ---
        Gw_basic = torch.stack(b_with_grad)   # (n_probes, n_params)
        Gwo_basic = torch.stack(b_wo_grad)
        Gw_neu = torch.stack(n_with_grad)
        Gwo_neu = torch.stack(n_wo_grad)

        out["basic_grad_ratio"] = (_gradnorm_var(Gw_basic) / (_gradnorm_var(Gwo_basic) + 1e-30))
        out["neu_grad_ratio"] = (_gradnorm_var(Gw_neu) / (_gradnorm_var(Gwo_neu) + 1e-30))
        out["basic_grad_var_with"] = _gradnorm_var(Gw_basic)
        out["basic_grad_var_wo"] = _gradnorm_var(Gwo_basic)
        out["neu_grad_var_with"] = _gradnorm_var(Gw_neu)
        out["neu_grad_var_wo"] = _gradnorm_var(Gwo_neu)
        # per-parameter-dim variance, averaged (cross-check against norm-based summary)
        out["basic_grad_perdim_var_with"] = Gw_basic.var(dim=0, unbiased=True).mean().item()
        out["basic_grad_perdim_var_wo"] = Gwo_basic.var(dim=0, unbiased=True).mean().item()
        out["neu_grad_perdim_var_with"] = Gw_neu.var(dim=0, unbiased=True).mean().item()
        out["neu_grad_perdim_var_wo"] = Gwo_neu.var(dim=0, unbiased=True).mean().item()

    finally:
        f.gumbel_soft_layer.forward = orig

    return out


def _flat(grads, params):
    return torch.cat([
        (g if g is not None else torch.zeros_like(p)).reshape(-1)
        for g, p in zip(grads, params)
    ])


def _gradnorm_var(G):
    """Variance across probes of the per-probe gradient-vector norm.
    G: (n_probes, n_params)."""
    norms = G.norm(dim=1)
    return norms.var(unbiased=True).item()