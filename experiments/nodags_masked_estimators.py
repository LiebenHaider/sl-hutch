"""
nodags_masked_estimators.py
===========================

Install masked log-det estimators into NODAGS's iResBlock

NODAGS basic:   delta = -1/k * coeff_fn(k) * tr
NODAGS neumann: neumann_vjp += (-1) * coeff_fn(k) * vjp

diag(J)=0 (self-loop mask) makes both unbiased.
"""

import torch


def basic_logdet_estimator_masked(g, x, n_power_series, vareps, coeff_fn, training,
                                  mask_structural_zero=False):
    vjp = vareps
    logdetgrad = torch.tensor(0.).to(x)
    for k in range(1, n_power_series + 1):
        vjp = torch.autograd.grad(g, x, vjp, create_graph=training, retain_graph=True)[0]
        if k == 1 and mask_structural_zero:
            continue                                   # skip structural-zero k=1
        tr = torch.sum(vjp.view(x.shape[0], -1) * vareps.view(x.shape[0], -1), 1)
        delta = -1 / k * coeff_fn(k) * tr              # nodags convention: -1/k
        logdetgrad = logdetgrad + delta
    return logdetgrad


def neumann_logdet_estimator_masked(g, x, n_power_series, vareps, coeff_fn, training,
                                    mask_structural_zero=False):
    vjp = vareps
    # k=0 seed: vareps, or 0 if masking the structural zero
    neumann_vjp = torch.zeros_like(vareps) if mask_structural_zero else vareps
    with torch.no_grad():
        for k in range(1, n_power_series + 1):
            vjp = torch.autograd.grad(g, x, vjp, retain_graph=True)[0]
            neumann_vjp = neumann_vjp + (-1) * coeff_fn(k) * vjp    # Nodags: fixed -1
    vjp_jac = torch.autograd.grad(g, x, neumann_vjp, create_graph=training)[0]
    logdetgrad = torch.sum(vjp_jac.view(x.shape[0], -1) * vareps.view(x.shape[0], -1), 1)
    return logdetgrad
