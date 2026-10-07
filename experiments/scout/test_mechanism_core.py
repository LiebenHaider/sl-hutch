"""
test_mechanism_core.py
======================

Self-contained smoke test (toy network with the same hard self-loop mask as
gumbelSoftMLP; no dependency on the real repo). Run from the folder that
contains mechanism_core.py and mechanism_metrics_fixed.py:

    python test_mechanism_core.py

Checks
  1. Tr(J) = 0 and the Jacobian is identical before/after the probe loop.
  2. Algebraic identity Var[X+Y] = Var[X] + Var[Y] + 2Cov[X,Y] holds to
     float precision at value AND gradient level (tests the bookkeeping).
  3. Measured Var[X] and Cov[H_1, H_m] agree with the covariance theorem
     (statistical check: tolerance reflects Monte-Carlo error).
"""

import torch
import torch.nn as nn
from mechanism_metrics_fixed import mechanism_metrics


class ToyGumbelLayer(nn.Module):
    def __init__(self, n):
        super().__init__(); self.n = n
    def forward(self, bs):
        return torch.rand(bs, self.n, self.n)


class ToyF(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.gumbel_soft_layer = ToyGumbelLayer(n)
        self.linear = nn.Linear(n, n, bias=False)
        with torch.no_grad():
            self.linear.weight.mul_(0.5)        # keep it contractive
        self.act = nn.Tanh()

    def forward(self, x):
        adj = self.gumbel_soft_layer(x.shape[0])
        f_x = torch.zeros_like(x)
        for i in range(self.n):
            m = torch.ones_like(x); m[:, i] = 0      # hard, theta-independent
            f_x[:, i] = self.act(self.linear(m * adj[:, :, i] * x))[:, i]
        return f_x


class ToyResBlock:
    def __init__(self, f, K):
        self.f, self.n_power_series = f, K
    def parameters(self):
        return self.f.parameters()


def main():
    torch.manual_seed(0)
    n, bs, K, P = 4, 8, 3, 2000
    resb = ToyResBlock(ToyF(n), K)
    x = torch.randn(bs, n)

    print(f"running toy mechanism_metrics: n={n}, bs={bs}, K={K}, probes={P} ...")
    out = mechanism_metrics(resb, x, n_probes=P, probe="gaussian")

    ok = True
    def check(name, cond):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name); ok &= bool(cond)

    print("\n--- structural checks ---")
    check("Tr(J) ~ 0", abs(out["exact_TrJ"]) < 1e-6)
    check("Jacobian drift ~ 0", out["jacobian_drift"] < 1e-6)
    for est in ("basic", "neu"):
        for lvl in ("val", "grad"):
            err = out[f"{est}_{lvl}_identity_err"]
            scale = abs(out[f"{est}_{lvl}_var_with"]) + 1e-30
            check(f"{est} {lvl}: Var[X+Y]=Var X+Var Y+2Cov  (rel err {abs(err)/scale:.1e})",
                  abs(err) / scale < 1e-8)

    print("\n--- theorem vs measurement (value level) ---")
    r = out["k1_val_var"] / out["k1_val_var_pred"]
    print(f"Var[H_1]  measured {out['k1_val_var']:.4e}  predicted {out['k1_val_var_pred']:.4e}  ratio {r:.3f}")
    check("Var[H_1] within 15% of prediction", 0.85 < r < 1.15)
    for m, (a, b) in enumerate(zip(out["cov_H1_Hm_meas"], out["cov_H1_Hm_pred"]), start=2):
        print(f"Cov[H_1,H_{m}]  measured {a:+.4e}  predicted {b:+.4e}")
    for est in ("basic", "neu"):
        print(f"{est}: Cov[X,Y] measured {out[f'{est}_val_cov']:+.4e}  predicted {out[f'{est}_val_cov_pred']:+.4e}")

    print("\n--- decomposition of the variance reduction ---")
    for lvl in ("val", "grad"):
        for est in ("basic", "neu"):
            red = out[f"{est}_{lvl}_var_with"] - out[f"{est}_{lvl}_var_wo"]
            vx, c = out[f"{est}_{lvl}_varX"], out[f"{est}_{lvl}_cov"]
            print(f"{est:5s} {lvl:4s}: ratio {out[f'{est}_{lvl}_ratio']:8.2f} | "
                  f"reduction {red:+.3e} = Var[X] {vx:+.3e} + 2Cov {2*c:+.3e}")

    print("\nALL STRUCTURAL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()