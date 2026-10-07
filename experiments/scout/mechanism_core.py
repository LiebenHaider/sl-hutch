"""
mechanism_core.py
=================

Shared measurement code for mechanism_metrics (NODAGS and scout wrappers).

Definitions (per probe, batch-averaged so every number is the variance of
the same scalar the wrappers' callers reason about):

  H_m  = v^T J^m v                       (per sample; mean over batch)
  Basic estimator   :  S = sum_{m=1..K}   -(1/m) H_m
        X = -H_1 (masked-out term),  Y = sum_{m=2..K} -(1/m) H_m
  Neumann surrogate :  S = H_1 - sum_{m=2..K+1} H_m
        X =  H_1 (masked-out term),  Y = -sum_{m=2..K+1} H_m
  unmasked = X + Y, masked = Y,  and always
        Var[X+Y] - Var[Y] = Var[X] + 2 Cov[X, Y].

Value level  : variances across probes of the batch-mean scalar S.
Gradient lvl : S is differentiated w.r.t. `params`; "variance" is the
               TRACE of the covariance matrix of the gradient vector across
               probes (sum of per-parameter variances). Unlike Var(||g||),
               this splits additively into Var(X) + Var(Y) + 2 Cov(X,Y).

Predictions (value level only) come from the covariance theorem
        Cov[H_1, H_m] = <J, J^m>_F + Tr(J^{m+1})      (diag(J) = 0)
Each sample has its own J_b and independent probe entries, so the variance
of the batch mean is (1/bs) * mean_b of the per-sample formula.

Probe distribution: "gaussian" (matches training, torch.randn_like) or
"rademacher". Var[X] and Cov[X, .] are identical under both because J has
zero diagonal; Var[Y] (hence the ratios) can differ.
"""

import torch


def _flat(grads, params):
    return torch.cat([
        (g if g is not None else torch.zeros_like(p)).reshape(-1)
        for g, p in zip(grads, params)
    ])


def _var(a):
    return torch.tensor(a, dtype=torch.float64).var(unbiased=True).item()


def _cov(a, b):
    a = torch.tensor(a, dtype=torch.float64)
    b = torch.tensor(b, dtype=torch.float64)
    return (((a - a.mean()) * (b - b.mean())).sum() / (len(a) - 1)).item()


def _trace_var(G):
    return G.double().var(dim=0, unbiased=True).sum().item()


def _trace_cov(Ga, Gb):
    Ga, Gb = Ga.double(), Gb.double()
    return (((Ga - Ga.mean(0)) * (Gb - Gb.mean(0))).sum() / (Ga.shape[0] - 1)).item()


def _diag_sum(M):
    return torch.diagonal(M, dim1=-2, dim2=-1).sum(-1)


def run_mechanism_metrics(make_g, x, params, K, n_probes=128, probe="gaussian"):
    """make_g(xr) -> g(xr) (bs, n), with all randomness already frozen.
    params: list of parameters the gradient variance is taken over."""
    assert K >= 2, "need K >= 2 so the masked estimator is non-empty"
    n, bs = x.shape[1], x.shape[0]
    out = {}

    def draw():
        if probe == "gaussian":
            return torch.randn_like(x)
        if probe == "rademacher":
            return torch.randint(0, 2, x.shape, device=x.device).float() * 2 - 1
        raise ValueError(f"unknown probe distribution: {probe}")

    def exact_J():
        xr = x.clone().requires_grad_(True)
        g = make_g(xr)
        J = torch.zeros(bs, n, n, device=x.device)
        for i in range(n):
            J[:, i, :] = torch.autograd.grad(g[:, i].sum(), xr, retain_graph=True)[0]
        return J.detach()

    # ---------------- exact Jacobian and theorem predictions ----------------
    J = exact_J()
    powers = [None, J]                      # powers[m] = J^m, up to K+2
    for _ in range(2, K + 3):
        powers.append(torch.bmm(powers[-1], J))

    cov_ps = {m: (J * powers[m]).sum((-1, -2)) + _diag_sum(powers[m + 1])
              for m in range(2, K + 2)}     # per-sample Cov[H_1, H_m]
    varX_ps = (J * J).sum((-1, -2)) + _diag_sum(powers[2])

    pred_varX = varX_ps.mean().item() / bs
    pred_cov_basic = sum(cov_ps[m].mean().item() / m for m in range(2, K + 1)) / bs
    pred_cov_neu = -sum(cov_ps[m].mean().item() for m in range(2, K + 2)) / bs
    pred_cov_Hm = [cov_ps[m].mean().item() / bs for m in range(2, K + 1)]

    out["exact_TrJ"] = _diag_sum(J).mean().item()
    out["exact_TrJ2"] = _diag_sum(powers[2]).mean().item()
    out["lemma1_var"] = pred_varX           # kept name; = predicted Var[X]
    out["k1_val_var_pred"] = pred_varX
    out["basic_val_cov_pred"] = pred_cov_basic
    out["neu_val_cov_pred"] = pred_cov_neu

    # ---------------- probe loop ----------------
    Hm = {m: [] for m in range(1, K + 1)}
    b_w, b_wo, n_w, n_wo = [], [], [], []
    bG_w, bG_wo, nG_w, nG_wo = [], [], [], []

    for _ in range(n_probes):
        v = draw()

        # ---- basic estimator ----
        xr = x.clone().requires_grad_(True)
        g = make_g(xr)
        vjp, terms = v, []
        for k in range(1, K + 1):
            vjp = torch.autograd.grad(g, xr, vjp, create_graph=True, retain_graph=True)[0]
            terms.append((v * vjp).sum(1))              # (bs,)
        w = [-1.0 / (k + 1) for k in range(K)]
        S_with = sum(w[k] * terms[k] for k in range(K)).mean()
        S_wo = sum(w[k] * terms[k] for k in range(1, K)).mean()
        b_w.append(S_with.item()); b_wo.append(S_wo.item())
        for m in range(1, K + 1):
            Hm[m].append(terms[m - 1].mean().item())
        bG_w.append(_flat(torch.autograd.grad(S_with, params, retain_graph=True,
                                              allow_unused=True), params))
        bG_wo.append(_flat(torch.autograd.grad(S_wo, params, retain_graph=True,
                                               allow_unused=True), params))

        # ---- neumann surrogate (accumulator detached, as in training) ----
        xr2 = x.clone().requires_grad_(True)
        g2 = make_g(xr2)
        acc, vjp2 = torch.zeros_like(v), v
        with torch.no_grad():
            for k in range(1, K + 1):
                vjp2 = torch.autograd.grad(g2, xr2, vjp2, retain_graph=True)[0]
                acc = acc - vjp2
        for seed_on, vals, grads in [(True, n_w, nG_w), (False, n_wo, nG_wo)]:
            nv = acc + v if seed_on else acc
            vj = torch.autograd.grad(g2, xr2, nv, create_graph=True, retain_graph=True)[0]
            S = (vj * v).sum(1).mean()
            vals.append(S.item())
            grads.append(_flat(torch.autograd.grad(S, params, retain_graph=True,
                                                   allow_unused=True), params))

    # ---------------- value-level statistics ----------------
    def value_block(prefix, with_l, wo_l, pred_varX_, pred_cov_):
        wl = torch.tensor(with_l, dtype=torch.float64)
        ol = torch.tensor(wo_l, dtype=torch.float64)
        xl = (wl - ol).tolist()
        vX, vY, c = _var(xl), _var(wo_l), _cov(xl, wo_l)
        vW = _var(with_l)
        out[f"{prefix}_val_varX"] = vX
        out[f"{prefix}_val_varY"] = vY
        out[f"{prefix}_val_cov"] = c
        out[f"{prefix}_val_var_with"] = vW
        out[f"{prefix}_val_var_wo"] = vY
        out[f"{prefix}_val_ratio"] = vW / (vY + 1e-30)
        out[f"{prefix}_val_identity_err"] = vW - (vX + vY + 2 * c)
        out[f"{prefix}_shift"] = wl.mean().item() - ol.mean().item()
        out[f"{prefix}_val_varX_pred"] = pred_varX_
        out[f"{prefix}_val_cov_pred"] = pred_cov_

    value_block("basic", b_w, b_wo, pred_varX, pred_cov_basic)
    value_block("neu", n_w, n_wo, pred_varX, pred_cov_neu)

    out["k1_mean"] = torch.tensor(Hm[1]).mean().item()
    out["k1_val_var"] = _var(Hm[1])
    out["cov_H1_Hm_meas"] = [_cov(Hm[1], Hm[m]) for m in range(2, K + 1)]
    out["cov_H1_Hm_pred"] = pred_cov_Hm

    # ---------------- gradient-level statistics ----------------
    def grad_block(prefix, Gw, Gwo):
        Gw, Gwo = torch.stack(Gw), torch.stack(Gwo)
        GX = Gw.double() - Gwo.double()
        vX, vY, c = _trace_var(GX), _trace_var(Gwo), _trace_cov(GX, Gwo)
        vW = _trace_var(Gw)
        out[f"{prefix}_grad_varX"] = vX
        out[f"{prefix}_grad_varY"] = vY
        out[f"{prefix}_grad_cov"] = c
        out[f"{prefix}_grad_var_with"] = vW
        out[f"{prefix}_grad_var_wo"] = vY
        out[f"{prefix}_grad_ratio"] = vW / (vY + 1e-30)
        out[f"{prefix}_grad_identity_err"] = vW - (vX + vY + 2 * c)

    grad_block("basic", bG_w, bG_wo)
    grad_block("neu", nG_w, nG_wo)

    # ---------------- determinism check ----------------
    out["jacobian_drift"] = (exact_J() - J).abs().max().item()
    return out