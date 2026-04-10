import torch

def train_flow(
    n_nodes=5,
    batch_size=64,
    epochs=200,
    lr=1e-3
):
    def random_cyclic_graph(n, density=0.4, spectral_scale=0.7):
        A = (torch.rand(n, n) < density).float()
        A.fill_diagonal_(0)
        W_init = torch.randn(n, n)
        W_init = W_init * A
        radius = torch.linalg.eigvals(W_init).abs().max()
        W_init = W_init / (radius + 1e-6) * spectral_scale
        return A, W_init

    A, W_init = random_cyclic_graph(n_nodes)

    W = torch.nn.Parameter(W_init.clone())
    b = torch.nn.Parameter(torch.zeros(n_nodes))

    def g_func(x, W, A):
        masked = W * A.expand(x.shape[0], -1, -1)
        return torch.bmm(x.unsqueeze(1), masked).squeeze(1) + b

    def lipschitz(W, A):
        return torch.linalg.matrix_norm(W * A, ord=2)

    optimizer = torch.optim.Adam([W, b], lr=lr)

    log_exact = []
    log_trace_k1_exact, log_trace_k2_exact, log_trace_k3_exact = [], [], []
    est_trace_k1, est_trace_k2, est_trace_k3 = [], [], []
    est_trace_total, est_trace_total_w1 = [], []

    n_edges = int(A.sum().item())
    spectral_radius = torch.linalg.eigvals(W_init).abs().max().item()
    print(f"Graph | nodes: {n_nodes}  edges: {n_edges}  spectral radius: {spectral_radius:.3f}")
    print(f"{'Epoch':>6}  {'NLL':>9}  {'logdet(exact)':>14}  {'tr(J^2)':>10}  {'Lipschitz':>10}  {'k2+k3 approx.':>13}")
    print("-" * 72)

    for epoch in range(epochs):
        x = torch.randn(batch_size, n_nodes, requires_grad=True)

        with torch.no_grad():
            func = lambda xi: g_func(xi, W, A)
            jac_full = torch.autograd.functional.jacobian(func, x)
            J = torch.einsum('bibj->bij', jac_full)

            eye = torch.eye(n_nodes).expand_as(J)
            _, exact_val = torch.linalg.slogdet(eye + J)
            log_exact.append(exact_val.mean().item())

            tr_k1 = torch.diagonal(J, dim1=-2, dim2=-1).sum(-1)
            log_trace_k1_exact.append(tr_k1.mean().item())

            J2 = torch.bmm(J, J)
            tr_k2 = torch.diagonal(J2, dim1=-2, dim2=-1).sum(-1)
            log_trace_k2_exact.append(tr_k2.mean().item())

            J3 = torch.bmm(J2, J)
            tr_k3 = torch.diagonal(J3, dim1=-2, dim2=-1).sum(-1)
            log_trace_k3_exact.append(tr_k3.mean().item())

        samples = 4
        k1_list, k2_list, k3_list = [], [], []

        for _ in range(samples):
            xi = torch.randn(batch_size, n_nodes, requires_grad=True)
            v = (torch.randint(0, 2, (batch_size, n_nodes)).float() * 2 - 1)

            gx = g_func(xi, W, A)
            v1 = torch.autograd.grad(gx, xi, grad_outputs=v, create_graph=True)[0]
            k1_list.append(torch.sum(v * v1, dim=1).mean())

            v2 = torch.autograd.grad(gx, xi, grad_outputs=v1, create_graph=True)[0]
            k2_list.append(torch.sum(v * v2, dim=1).mean())

            v3 = torch.autograd.grad(gx, xi, grad_outputs=v2, create_graph=True)[0]
            k3_list.append(torch.sum(v * v3, dim=1).mean())

        ek1 = torch.stack(k1_list).mean()
        ek2 = torch.stack(k2_list).mean()
        ek3 = torch.stack(k3_list).mean()

        est_trace_k1.append(ek1.item())
        est_trace_k2.append((-0.5 * ek2).item())
        est_trace_k3.append((1/3 * ek3).item())
        est_trace_total.append((-0.5 * ek2 + 1/3 * ek3).item())
        est_trace_total_w1.append((ek1 - 0.5 * ek2 + 1/3 * ek3).item())

        optimizer.zero_grad()
        xi = torch.randn(batch_size, n_nodes, requires_grad=True)
        gx = g_func(xi, W, A)
        lip = lipschitz(W, A)
        log_det_approx = -0.5 * ek2 + 1/3 * ek3
        nll = 0.5 * torch.sum(gx**2, dim=1).mean() - log_det_approx + 0.1 * lip
        nll.backward()
        optimizer.step()

        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"{epoch:>6}  {nll.item():>9.4f}  {exact_val.mean().item():>14.4f}  "
                f"{tr_k2.mean().item():>10.4f}  {lip.item():>10.4f}  {log_det_approx.item():>13.4f}")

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
    }