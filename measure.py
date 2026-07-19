"""
measure.py
==========
"""

import torch
from estimators import basic_terms, neumann_scalar, rademacher


def exact_traces(g_func, x, K=3):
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
    vals = []
    for _ in range(samples):
        xi = make_x().requires_grad_(True)
        v = rademacher(xi.shape, device=xi.device)
        S = neumann_scalar(g_func, xi, v, K=K,
                           mask_structural_zero=mask_structural_zero,
                           create_graph=True)
        vals.append(S)
    return torch.stack(vals).mean().item()