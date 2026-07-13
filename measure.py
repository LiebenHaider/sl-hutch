"""
measure.py
==========

Model-agnostic measurement helpers. Given any residual branch `g_func`, compute
the exact per-order traces Tr(J^k) and the stochastic estimates for both the
basic and Neumann estimators. Nothing here knows about the toy vs the real
model -- tomorrow, pass gumbelSoftMLP's forward as `g_func`.

Keeps the ORIGINAL measurement style: `samples` probes per epoch, averaged
(matches the existing Figure 1 single-line aesthetic).
"""

import torch
from estimators import basic_terms, neumann_scalar, rademacher


def exact_traces(g_func, x, K=3):
    """
    Exact Tr(J^k), k=1..K, at point x, via the full Jacobian (small n only).
    Returns list [tr1, tr2, tr3] of batch-mean scalars, plus exact logdet.
    """
    n = x.shape[1]
    with torch.no_grad():
        func = lambda xi: g_func(xi)
        jac_full = torch.autograd.functional.jacobian(func, x)
        J = torch.einsum('bibj->bij', jac_full)

        eye = torch.eye(n, device=x.device).expand_as(J)
        _, exact_val = torch.linalg.slogdet(eye + J)

        traces = []
        Jp = J
        for k in range(1, K + 1):
            if k > 1:
                Jp = torch.bmm(J, Jp)
            tr = torch.diagonal(Jp, dim1=-2, dim2=-1).sum(-1)
            traces.append(tr.mean().item())
    return traces, exact_val.mean().item()


def basic_epoch_estimate(g_func, make_x, n_nodes, samples=4, K=3):
    """
    Average the basic per-term estimates over `samples` probes (matches the
    original code: fresh x and fresh probe per sample, then mean).
    Returns dict with per-term means: ek1, ek2, ek3.
    """
    per_k = [[] for _ in range(K)]
    for _ in range(samples):
        xi = make_x().requires_grad_(True)
        v = rademacher(xi.shape, device=xi.device)
        terms = basic_terms(g_func, xi, v, K=K, create_graph=True)
        for i, t in enumerate(terms):
            per_k[i].append(t)
    means = [torch.stack(col).mean().item() for col in per_k]
    return means  # [ek1, ek2, ek3]


def neumann_epoch_estimate(g_func, make_x, n_nodes, samples=4, K=3,
                           mask_structural_zero=False):
    """
    Average the Neumann surrogate scalar over `samples` probes. Because of the
    index shift, the standard (unmasked) surrogate's k=0 seed carries the Tr(J)
    contribution; masking initializes the accumulator at 0.

    Returns the mean surrogate scalar (a single number per epoch), matching the
    single-line aesthetic.
    """
    vals = []
    for _ in range(samples):
        xi = make_x().requires_grad_(True)
        v = rademacher(xi.shape, device=xi.device)
        S = neumann_scalar(g_func, xi, v, K=K,
                           mask_structural_zero=mask_structural_zero,
                           create_graph=True)
        vals.append(S)
    return torch.stack(vals).mean().item()