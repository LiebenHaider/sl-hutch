"""
nodags_diag_gate.py  --  Stage 1 diagonal gate for the NODAGS branch
====================================================================

Confirms diag(J)=0 on the gumbelSoftMLP residual branch (self-loops forbidden),
so Tr(J) is a structural zero. Precondition for everything else.

Run IN YOUR REPO (real NODAGS imports).
"""

import torch
from functions import gumbelSoftMLP        # <-- EDIT path if needed

def diag_gate(n_nodes=10, lip_constant=0.9, n_hidden=1, activation="tanh",
              batch=32, n_checks=5, seed=0):
    torch.manual_seed(seed)
    f = gumbelSoftMLP(n_nodes=n_nodes, lip_constant=lip_constant,
                      n_hidden=n_hidden, activation=activation,
                      graph_given=False)
    f.eval()

    worst = 0.0
    for _ in range(n_checks):
        x = torch.randn(batch, n_nodes)
        # freeze one Gumbel sample so J is coherent
        with torch.no_grad():
            frozen = f.gumbel_soft_layer(batch)
        orig = f.gumbel_soft_layer.forward
        f.gumbel_soft_layer.forward = lambda _b: frozen
        try:
            x = x.requires_grad_(True)
            g = f(x)
            for i in range(n_nodes):
                gi = g[:, i].sum()
                di = torch.autograd.grad(gi, x, retain_graph=True)[0][:, i]
                worst = max(worst, di.abs().max().item())
        finally:
            f.gumbel_soft_layer.forward = orig

    print("=" * 56)
    print("STAGE 1 -- DIAGONAL GATE (NODAGS gumbelSoftMLP)")
    print("=" * 56)
    print(f"max|J_ii| = {worst:.3e}")
    if worst < 1e-6:
        print("PASS: diag(J)=0. Tr(J) is a structural zero. Proceed.")
    else:
        print("FAIL: diag(J) nonzero. Investigate the self-loop mask.")
    print("=" * 56)
    return worst


if __name__ == "__main__":
    diag_gate()
