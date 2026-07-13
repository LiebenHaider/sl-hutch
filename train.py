"""
train.py
========

Toy contractive graph flow, adjusted from the user's original train_flow.
Same linear residual branch, same graph construction (cycles of length >= 2,
no self-loops so Tr(J)=0 is the structural zero), same training loop and print
format. The ONLY additions are recording, each epoch, the stochastic estimates
for BOTH the basic estimator and the Neumann surrogate, using the shared
measurement functions so tomorrow's gumbelSoftMLP port is a one-function swap.

Standalone: does NOT import anything from the DCCD-CONF repo.
"""

import torch
from measure import (exact_traces, basic_epoch_estimate,
                     neumann_epoch_estimate)


def train_flow(n_nodes=5, batch_size=64, epochs=200, lr=1e-3, samples=4, K=3):

    def random_cyclic_graph(n, density=0.4, spectral_scale=0.7):
        A = (torch.rand(n, n) < density).float()
        A.fill_diagonal_(0)                      # no self-loops -> Tr(J)=0 (k=1 zero)
        W_init = torch.randn(n, n)
        W_init = W_init * A
        radius = torch.linalg.eigvals(W_init).abs().max()
        W_init = W_init / (radius + 1e-6) * spectral_scale
        return A, W_init

    A, W_init = random_cyclic_graph(n_nodes)

    W = torch.nn.Parameter(W_init.clone())
    b = torch.nn.Parameter(torch.zeros(n_nodes))

    def g_func(x):
        # residual branch g(x) = x (W ⊙ A) + b   ; J = (W⊙A)^T, diag(J)=0
        masked = (W * A).expand(x.shape[0], -1, -1)
        return torch.bmm(x.unsqueeze(1), masked).squeeze(1) + b

    def lipschitz():
        return torch.linalg.matrix_norm(W * A, ord=2)

    def make_x():
        return torch.randn(batch_size, n_nodes)

    optimizer = torch.optim.Adam([W, b], lr=lr)

    # --- recording buffers ---
    log_exact = []
    log_trace_k1_exact, log_trace_k2_exact, log_trace_k3_exact = [], [], []

    # BASIC estimator (standard, per-term)
    est_trace_k1, est_trace_k2, est_trace_k3 = [], [], []
    est_trace_total, est_trace_total_w1 = [], []

    # NEUMANN surrogate (masked vs unmasked scalar per epoch)
    neu_unmasked, neu_masked = [], []

    n_edges = int(A.sum().item())
    spectral_radius = torch.linalg.eigvals(W_init).abs().max().item()
    print(f"Graph | nodes: {n_nodes}  edges: {n_edges}  spectral radius: {spectral_radius:.3f}")
    print(f"{'Epoch':>6}  {'NLL':>9}  {'logdet(exact)':>14}  {'tr(J^2)':>10}  {'Lipschitz':>10}  {'k2+k3 approx.':>13}")
    print("-" * 72)

    for epoch in range(epochs):
        x = make_x().requires_grad_(True)

        # --- exact quantities ---
        traces, exact_val = exact_traces(g_func, x, K=K)
        log_exact.append(exact_val)
        log_trace_k1_exact.append(traces[0])
        log_trace_k2_exact.append(traces[1])
        log_trace_k3_exact.append(traces[2])

        # --- BASIC estimator (standard, per-term) ---
        ek1, ek2, ek3 = basic_epoch_estimate(g_func, make_x, n_nodes,
                                              samples=samples, K=K)
        est_trace_k1.append(ek1)
        est_trace_k2.append(-0.5 * ek2)
        est_trace_k3.append(1/3 * ek3)
        est_trace_total.append(-0.5 * ek2 + 1/3 * ek3)
        est_trace_total_w1.append(ek1 - 0.5 * ek2 + 1/3 * ek3)

        # --- NEUMANN surrogate (unmasked vs masked scalar) ---
        neu_unmasked.append(neumann_epoch_estimate(g_func, make_x, n_nodes,
                            samples=samples, K=K, mask_structural_zero=False))
        neu_masked.append(neumann_epoch_estimate(g_func, make_x, n_nodes,
                          samples=samples, K=K, mask_structural_zero=True))

        # --- optimization step (matches original: trains on k>=2 logdet) ---
        # Recompute the log-det approximation as a DIFFERENTIABLE tensor for the
        # gradient step (the recorded ek2/ek3 above are floats for plotting).
        optimizer.zero_grad()
        xi = make_x().requires_grad_(True)
        v = (torch.randint(0, 2, (batch_size, n_nodes)).float() * 2 - 1)
        gx = g_func(xi)
        v1 = torch.autograd.grad(gx, xi, grad_outputs=v, create_graph=True)[0]
        v2 = torch.autograd.grad(gx, xi, grad_outputs=v1, create_graph=True)[0]
        d_k2 = torch.sum(v * v2, dim=1).mean()
        v3 = torch.autograd.grad(gx, xi, grad_outputs=v2, create_graph=True)[0]
        d_k3 = torch.sum(v * v3, dim=1).mean()
        log_det_approx = -0.5 * d_k2 + 1/3 * d_k3
        lip = lipschitz()
        nll = 0.5 * torch.sum(gx**2, dim=1).mean() - log_det_approx + 0.1 * lip
        nll.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"{epoch:>6}  {nll.item():>9.4f}  {exact_val:>14.4f}  "
                  f"{traces[1]:>10.4f}  {lip.item():>10.4f}  {log_det_approx.item():>13.4f}")

    print("-" * 72)
    print(f"Finished. Final NLL: {nll.item():.4f}  |  logdet shift: {log_exact[0]:.4f} -> {log_exact[-1]:.4f}")

    return {
        "log_exact":          log_exact,
        "log_trace_k1_exact": log_trace_k1_exact,
        "log_trace_k2_exact": log_trace_k2_exact,
        "log_trace_k3_exact": log_trace_k3_exact,
        "est_trace_k1":       est_trace_k1,
        "est_trace_k2":       est_trace_k2,
        "est_trace_k3":       est_trace_k3,
        "est_trace_total":    est_trace_total,
        "est_trace_total_w1": est_trace_total_w1,
        "neu_unmasked":       neu_unmasked,
        "neu_masked":         neu_masked,
        "Adjacency matrix":   A,
    }