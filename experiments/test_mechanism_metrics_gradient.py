"""
test_mechanism_metrics_fixed.py
================================
"""

import torch
import torch.nn as nn
from mechanism_metrics_gradient import mechanism_metrics


class ToyGumbelLayer(nn.Module):
    """Stand-in for GumbelAdjacency: returns a fixed random adjacency
    per batch size, no learnable params (keeps the toy test simple)."""
    def __init__(self, n_nodes):
        super().__init__()
        self.n_nodes = n_nodes

    def forward(self, batch_size):
        # (batch, n, n) adjacency in [0,1], same for every call unless frozen externally
        torch.manual_seed(123)
        return torch.rand(batch_size, self.n_nodes, self.n_nodes)


class ToyGumbelSoftMLP(nn.Module):
    """Minimal stand-in for gumbelSoftMLP: has the same hard, theta-independent
    self-loop mask as the real one, one learnable linear layer per node's
    incoming aggregation, activation in between."""
    def __init__(self, n_nodes):
        super().__init__()
        self.n_nodes = n_nodes
        self.gumbel_soft_layer = ToyGumbelLayer(n_nodes)
        self.linear = nn.Linear(n_nodes, n_nodes, bias=False)
        self.act = nn.Tanh()

    def forward(self, x):
        bs = x.shape[0]
        graph_adj = self.gumbel_soft_layer(bs)  # (bs, n, n)
        f_x = torch.zeros_like(x)
        for i in range(self.n_nodes):
            self_loop_mask = torch.ones_like(x)
            self_loop_mask[:, i] = 0  # hard, theta-independent: diag(J) = 0 always
            masked_in = self_loop_mask * graph_adj[:, :, i] * x
            f_i = self.act(self.linear(masked_in))[:, i]
            f_x[:, i] = f_i
        return f_x


class ToyResBlock:
    """Minimal stand-in exposing exactly what mechanism_metrics needs."""
    def __init__(self, f):
        self.f = f

    def parameters(self):
        return self.f.parameters()


def main():
    torch.manual_seed(0)
    n_nodes = 4
    bs = 8

    f = ToyGumbelSoftMLP(n_nodes)
    resb = ToyResBlock(f)
    x = torch.randn(bs, n_nodes)

    print("Running mechanism_metrics (this calls the network many times, "
          "should take a few seconds at this tiny size)...")
    out = mechanism_metrics(resb, x, n_probes=16, K=3)  # small probes/K for a fast smoke test

    print("\n--- Sanity checks ---")
    # 1) diag(J) should be numerically ~0 given the hard mask
    print(f"exact_TrJ  (~0 expected): {out['exact_TrJ']:.3e}")

    # 2) all outputs should be finite, no NaNs
    bad = {k: v for k, v in out.items() if not _is_finite(v)}
    if bad:
        print(f"FAIL: non-finite outputs found: {bad}")
    else:
        print("PASS: all outputs finite.")

    # 3) value-variance keys and grad-variance keys should both be present
    #    and clearly distinguishable now.
    expected_keys = [
        "exact_TrJ", "exact_TrJ2", "lemma1_var",
        "k1_val_var", "k1_mean",
        "basic_val_ratio", "neu_val_ratio", "basic_shift", "neu_shift",
        "basic_grad_ratio", "neu_grad_ratio",
        "basic_grad_var_with", "basic_grad_var_wo",
        "neu_grad_var_with", "neu_grad_var_wo",
        "basic_grad_perdim_var_with", "basic_grad_perdim_var_wo",
        "neu_grad_perdim_var_with", "neu_grad_perdim_var_wo",
    ]
    missing = [k for k in expected_keys if k not in out]
    if missing:
        print(f"FAIL: missing expected keys: {missing}")
    else:
        print("PASS: all expected keys present.")

    print("\n--- Full output ---")
    for k, v in out.items():
        print(f"  {k:32s} = {v:.6e}" if isinstance(v, float) else f"  {k:32s} = {v}")


def _is_finite(v):
    if isinstance(v, float):
        return v == v and abs(v) != float("inf")  # NaN check + inf check
    return True


if __name__ == "__main__":
    main()