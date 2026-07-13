"""
estimators.py
=============

Shared, model-agnostic log-determinant trace estimators for contractive
residual flows. Both estimators take a callable `g` (the residual branch) and a
point `x`; they never assume anything about the DCCD-CONF repo. Tomorrow, swap
the toy `g_func` for `gumbelSoftMLP.forward` and these functions work unchanged.

Two estimators:

  basic_terms(...)   -> returns the per-term Taylor trace estimates
                        tr_k = eps^T J^k eps  for k = 1..K.
                        This is the "standard" estimator: each term is a
                        separate, interpretable trace. Masking k=1 = dropping
                        that term. Value-side; variance is directly the
                        variance of the log-det estimate.

  neumann_scalar(...) -> returns the Neumann surrogate scalar S = eps^T J w,
                        with w the frozen accumulator
                        w = sum_{k=0}^{K} (-1)^k (J^T)^k eps.
                        Gradient-side surrogate. Masking the structural zero
                        here means initializing the accumulator at 0 instead of
                        eps (the k=0 term), because the final J shifts indices
                        by one: the k=0 seed -> eps^T J eps -> Tr(J).

Both take `mask_structural_zero`:
  - basic:   drops the k=1 term.
  - neumann: initializes the accumulator at 0 (drops the k=0 term).
"""

import torch


def _vjp(g, x, v, create_graph):
    """Vector-Jacobian product v -> J^T v, where J = dg/dx."""
    return torch.autograd.grad(g, x, grad_outputs=v, create_graph=create_graph,
                               retain_graph=True)[0]


def basic_terms(g_func, x, vareps, K=3, create_graph=False):
    """
    Per-term Hutchinson trace estimates tr_k = eps^T J^k eps for k=1..K.

    Returns a list [tr_1, tr_2, ..., tr_K], each a scalar tensor (batch mean).
    Implicit J: uses repeated VJPs, never forms the matrix.
    """
    x = x.requires_grad_(True)
    g = g_func(x)
    terms = []
    vjp = vareps
    for k in range(1, K + 1):
        vjp = _vjp(g, x, vjp, create_graph=create_graph)   # (J^T)^k eps
        tr_k = torch.sum(vareps * vjp, dim=1).mean()        # eps^T J^k eps (batch mean)
        terms.append(tr_k)
    return terms


def basic_logdet(terms, mask_structural_zero=False):
    """
    Assemble the truncated log-det estimate from per-term traces:
        logdet ~ sum_k (-1)^{k+1}/k * tr_k
    If mask_structural_zero, drop the k=1 term (index 0 of `terms`).
    Returns (logdet_estimate, k1_term_value).
    """
    logdet = torch.zeros((), device=terms[0].device)
    for i, tr_k in enumerate(terms):
        k = i + 1
        if k == 1 and mask_structural_zero:
            continue
        logdet = logdet + ((-1) ** (k + 1)) / k * tr_k
    k1_val = terms[0]
    return logdet, k1_val


def neumann_scalar(g_func, x, vareps, K=3, coeff_fn=None,
                   mask_structural_zero=False, create_graph=False):
    """
    Neumann surrogate scalar S = eps^T J w, with frozen accumulator
        w = sum_{k=0}^{K} (-1)^k c_k (J^T)^k eps.

    - Standard:  w initialized at eps (the k=0 identity term).
    - Masked:    w initialized at 0  (drops k=0 -> removes the Tr(J) term that
                 the final J produces from the seed).

    coeff_fn(k): per-term weight c_k (default 1). c_0 is always 1 (bare seed).

    Note: for pure Claim-A variance measurement we set create_graph=False and
    look at the scalar's variance across probes. For the true gradient-side
    story (tomorrow) create_graph=True and differentiate S wrt parameters.
    """
    if coeff_fn is None:
        coeff_fn = lambda k: 1.0

    x = x.requires_grad_(True)
    g = g_func(x)

    # frozen accumulator, built without tracking gradients
    with torch.no_grad():
        vjp = vareps
        if mask_structural_zero:
            neumann_vjp = torch.zeros_like(vareps)   # drop k=0 seed
        else:
            neumann_vjp = vareps.clone()             # k=0 identity term
        for k in range(1, K + 1):
            vjp = torch.autograd.grad(g, x, grad_outputs=vjp,
                                      retain_graph=True)[0]   # (J^T)^k eps
            neumann_vjp = neumann_vjp + ((-1) ** k) * coeff_fn(k) * vjp

    # single (optionally grad-tracked) Jacobian multiply, then contract
    vjp_jac = torch.autograd.grad(g, x, grad_outputs=neumann_vjp,
                                  create_graph=create_graph, retain_graph=True)[0]
    S = torch.sum(vjp_jac * vareps, dim=1).mean()
    return S


def rademacher(shape, device=None):
    return (torch.randint(0, 2, shape, device=device).float() * 2 - 1)