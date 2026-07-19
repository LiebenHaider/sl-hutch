"""
estimators.py
=============
"""

import torch


def _vjp(g, x, v, create_graph):
    """Vector-Jacobian product"""
    return torch.autograd.grad(g, x, grad_outputs=v, create_graph=create_graph,
                               retain_graph=True)[0]


def basic_terms(g_func, x, vareps, K=3, create_graph=False):
    x = x.requires_grad_(True)
    g = g_func(x)
    terms = []
    vjp = vareps
    for k in range(1, K + 1):
        vjp = _vjp(g, x, vjp, create_graph=create_graph)   # (J^T)^k eps
        tr_k = torch.sum(vareps * vjp, dim=1).mean()        # eps^T J^k eps
        terms.append(tr_k)
    return terms


def basic_logdet(terms, mask_structural_zero=False):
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

    if coeff_fn is None:
        coeff_fn = lambda k: 1.0

    x = x.requires_grad_(True)
    g = g_func(x)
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

    vjp_jac = torch.autograd.grad(g, x, grad_outputs=neumann_vjp,
                                  create_graph=create_graph, retain_graph=True)[0]
    S = torch.sum(vjp_jac * vareps, dim=1).mean()
    return S


def rademacher(shape, device=None):
    return (torch.randint(0, 2, shape, device=device).float() * 2 - 1)