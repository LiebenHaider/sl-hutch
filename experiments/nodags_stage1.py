"""
nodags_stage1.py  --  Stage 1 controlled experiment on NODAGS
=============================================================

The clean controlled model: NODAGS iResBlock(gumbelSoftMLP) trained on
nonlinearSEM data, no confounders (NODAGS has none), observational only.
Masked vs unmasked, EXTENSIVE per-epoch logging so we can see exactly what
masking does without the DCCD confounds.

Logged per epoch (everything):
  MECHANISM:  exact Tr(J), Tr(J^2); k=1 term variance; variance ratio (basic
              & neumann); unbiasedness shift (basic & neumann); Lemma-1 var
  DOWNSTREAM: train NLL, val NLL; SHD, AUROC, AUPRC vs true graph
  OPTIMIZATION: loss, grad-norm (total), grad-norm of the log-det term,
              adjacency commitment
  All at a frozen observational J for the mechanism metrics.

Run IN YOUR REPO. EDIT import paths.
"""

import numpy as np
import torch
import torch.nn as nn

# NODAGS real modules (EDIT paths)
from functions import gumbelSoftMLP
from resblock import iResBlock
import resblock as resblock_mod
from structuralModels import nonlinearSEM, standard_normal_logprob
from graph import cyclic_graph_generator  # or DirectedGraphGenerator

from nodags_masked_estimators import (basic_logdet_estimator_masked,
                                      neumann_logdet_estimator_masked)


# ======================================================================
# 1. Masking injection: monkey-patch NODAGS's estimators with maskable ones.
# ======================================================================
_MASK = False

def _basic(g, x, nps, ve, cf, tr):
    return basic_logdet_estimator_masked(g, x, nps, ve, cf, tr, mask_structural_zero=_MASK)

def _neumann(g, x, nps, ve, cf, tr):
    return neumann_logdet_estimator_masked(g, x, nps, ve, cf, tr, mask_structural_zero=_MASK)

def install_masking():
    resblock_mod.basic_logdet_estimator = _basic
    resblock_mod.neumann_logdet_estimator = _neumann

def set_mask(flag):
    global _MASK
    _MASK = flag


# ======================================================================
# 2. Data: nonlinearSEM (no confounders in NODAGS), observational + optional inter.
# ======================================================================
def make_data(n_nodes, n_samples, noise_scale, seed, observational_only=True,
              n_interventions=None, device="cpu"):
    np.random.seed(seed); torch.manual_seed(seed)
    import random as _r; _r.seed(seed)
    graph = cyclic_graph_generator(n_nodes=n_nodes, expected_density=2, num_cycles=3)
    sem = nonlinearSEM(graph=graph, act_fun="tanh", noise_scale=noise_scale,
                       n_hidden=1, device=device, contractive=True)

    if observational_only:
        inter_sets = [[None]]
    else:
        k = n_interventions or n_nodes
        inter_sets = [[None]] + [[i] for i in range(k)]

    datasets = [sem.generateData(n_samples=n_samples, intervention_set=s)
                for s in inter_sets]
    # true graph (i->j convention); nonlinearSEM stores it in the graph adjacency
    import networkx as nx
    true_W = nx.to_numpy_array(graph)
    return datasets, inter_sets, true_W, sem


# ======================================================================
# 3. Metrics
# ======================================================================
def edge_metrics(P, true_W, threshold=0.5, transpose_true=False):
    from sklearn.metrics import roc_auc_score, average_precision_score
    P = P.detach().cpu().numpy() if torch.is_tensor(P) else np.asarray(P)
    W = np.asarray(true_W).T if transpose_true else np.asarray(true_W)
    Gt = (np.abs(W) > 1e-8).astype(int); np.fill_diagonal(Gt, 0)
    Gl = (P > threshold).astype(int);    np.fill_diagonal(Gl, 0)
    shd = int((Gl != Gt).sum())
    off = ~np.eye(P.shape[0], dtype=bool)
    yt, ys = Gt[off].ravel(), P[off].ravel()
    try:
        au = roc_auc_score(yt, ys) if yt.sum() > 0 else float("nan")
        ap = average_precision_score(yt, ys) if yt.sum() > 0 else float("nan")
    except Exception:
        au = ap = float("nan")
    return shd, au, ap, int(Gt.sum()), int(Gl.sum())


@torch.no_grad()
def _frozen_adj(f, bs):
    frozen = f.gumbel_soft_layer(bs)
    orig = f.gumbel_soft_layer.forward
    f.gumbel_soft_layer.forward = lambda _b: frozen
    return orig


def mechanism_metrics(resb, x, n_probes=128, K=5):
    """Exact traces, k=1 variance, ratio, unbiasedness at a frozen observational J."""
    f = resb.f
    n = x.shape[1]; bs = x.shape[0]
    orig = _frozen_adj(f, bs)
    out = {}
    try:
        # exact J
        xr = x.clone().requires_grad_(True)
        g = f(xr)
        J = torch.zeros(bs, n, n)
        for i in range(n):
            J[:, i, :] = torch.autograd.grad(g[:, i].sum(), xr, retain_graph=True)[0]
        J = J.detach()
        trJ = torch.diagonal(J, dim1=-2, dim2=-1).sum(-1).mean().item()
        J2 = torch.bmm(J, J)
        trJ2 = torch.diagonal(J2, dim1=-2, dim2=-1).sum(-1).mean().item()
        idx = torch.arange(n); Joff = J.clone(); Joff[:, idx, idx] = 0
        lemma1 = (Joff**2 + Joff*Joff.transpose(-1, -2)).sum((-1, -2)).mean().item()

        # probes: basic k=1 term, and masked/unmasked logdet values (basic & neumann)
        def rade():
            return (torch.randint(0, 2, x.shape).float() * 2 - 1)
        cf = lambda k: 1.0
        b_k1, b_with, b_wo, n_with, n_wo = [], [], [], [], []
        for _ in range(n_probes):
            v = rade()
            xr = x.clone().requires_grad_(True); g = f(xr)
            # basic per-term
            vjp = v; terms = []
            for k in range(1, K+1):
                vjp = torch.autograd.grad(g, xr, vjp, retain_graph=True)[0]
                terms.append(torch.sum(v*vjp, 1).mean().item())
            b_k1.append(terms[0])
            b_with.append(sum(-1/(k+1)*terms[k] for k in range(K)))
            b_wo.append(sum(-1/(k+1)*terms[k] for k in range(K) if k != 0))
            # neumann with/without seed
            for seed_mask, acc in [(False, n_with), (True, n_wo)]:
                xr2 = x.clone().requires_grad_(True); g2 = f(xr2)
                nv = torch.zeros_like(v) if seed_mask else v.clone()
                vjp2 = v
                with torch.no_grad():
                    for k in range(1, K+1):
                        vjp2 = torch.autograd.grad(g2, xr2, vjp2, retain_graph=True)[0]
                        nv = nv + (-1)*vjp2
                vj = torch.autograd.grad(g2, xr2, nv, retain_graph=True)[0]
                acc.append(torch.sum(vj*v, 1).mean().item())
        t = lambda a: torch.tensor(a)
        out["exact_TrJ"] = trJ; out["exact_TrJ2"] = trJ2; out["lemma1_var"] = lemma1/bs
        out["k1_mean"] = t(b_k1).mean().item()
        out["k1_var"] = t(b_k1).var(unbiased=True).item()
        out["basic_ratio"] = (t(b_with).var()/ (t(b_wo).var()+1e-30)).item()
        out["neu_ratio"] = (t(n_with).var()/ (t(n_wo).var()+1e-30)).item()
        out["basic_shift"] = (t(b_with).mean()-t(b_wo).mean()).item()
        out["neu_shift"] = (t(n_with).mean()-t(n_wo).mean()).item()
    finally:
        f.gumbel_soft_layer.forward = orig
    return out


# ======================================================================
# 4. NLL (NODAGS convention) on a set of data
# ======================================================================
def dataset_nll(resb, data_np, intervention_set, noise_scale):
    resb.eval()
    x = torch.tensor(data_np, dtype=torch.float)
    n = x.shape[1]
    observed = np.setdiff1d(np.arange(n), intervention_set if intervention_set[0] is not None else [])
    e, logdetgrad = resb(x, intervention_set, logdet=True, neumann_grad=False)
    logpe = standard_normal_logprob(e[:, observed], noise_scale=noise_scale).sum(1)
    logpx = logpe + logdetgrad.view(-1)
    n_obs = len(observed)
    return (-logpx.mean().item()) / n_obs      # per-dimension


# ======================================================================
# 5. Training with extensive logging
# ======================================================================
def train(resb, datasets, inter_sets, true_W, noise_scale, epochs=100, lr=1e-3,
          batch_size=256, measure_every=1, n_probes=128, seed=0, transpose_true=False,
          log=None):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(resb.parameters(), lr=lr)
    # stack observational data for training batches
    obs_idx = [i for i, s in enumerate(inter_sets) if s[0] is None]
    X = np.vstack([datasets[i] for i in obs_idx]).astype(np.float32)
    n = X.shape[1]
    history = []

    for epoch in range(epochs):
        resb.train()
        perm = np.random.permutation(len(X))
        ep_loss, ep_gnorm, ep_ldg_gnorm, nb = 0.0, 0.0, 0.0, 0
        for b in range(0, len(X) - batch_size + 1, batch_size):
            xb = torch.tensor(X[perm[b:b+batch_size]])
            opt.zero_grad()
            e, logdetgrad = resb(xb, [None], logdet=True, neumann_grad=True)
            logpe = standard_normal_logprob(e, noise_scale=noise_scale).sum(1)
            logpx = logpe + logdetgrad.view(-1)
            loss = -logpx.mean()
            loss.backward()
            # grad norms
            gtot = torch.sqrt(sum((p.grad**2).sum() for p in resb.parameters() if p.grad is not None))
            opt.step()
            for m in resb.f.modules():
                if hasattr(m, "compute_weight"):
                    m.compute_weight(update=True, n_iterations=5)
            ep_loss += loss.item(); ep_gnorm += gtot.item(); nb += 1
        ep_loss /= max(nb,1); ep_gnorm /= max(nb,1)

        if epoch % measure_every == 0:
            rec = {"epoch": epoch, "train_loss": ep_loss, "grad_norm": ep_gnorm}
            # mechanism metrics at frozen observational J
            xm = torch.tensor(X[:batch_size])
            rec.update(mechanism_metrics(resb, xm, n_probes=n_probes))
            # downstream: val NLL over all sets; structure recovery
            nlls = [dataset_nll(resb, datasets[i], inter_sets[i], noise_scale)
                    for i in range(len(datasets))]
            rec["val_nll"] = float(np.mean(nlls))
            shd, au, ap, nt, nl = edge_metrics(resb.f.get_w_adj(), true_W,
                                               transpose_true=transpose_true)
            rec.update(dict(shd=shd, auroc=au, auprc=ap, n_true=nt, n_learned=nl))
            with torch.no_grad():
                rec["adj_commit"] = (resb.f.get_w_adj() - 0.5).abs().mean().item()
            history.append(rec)
            print(f"ep {epoch:3d} | loss={ep_loss:.3f} gnorm={ep_gnorm:.2e} "
                  f"| TrJ={rec['exact_TrJ']:+.1e} k1var={rec['k1_var']:.2e} "
                  f"bratio={rec['basic_ratio']:.1f} nratio={rec['neu_ratio']:.1f} "
                  f"shift(b/n)={rec['basic_shift']:+.1e}/{rec['neu_shift']:+.1e} "
                  f"| nll={rec['val_nll']:.3f} SHD={shd} AUROC={au:.3f} AUPRC={ap:.3f} "
                  f"| adj={rec['adj_commit']:.3f}")
    return history


# ======================================================================
# 6. Run masked vs unmasked, paired
# ======================================================================
def run_stage1(n_nodes=10, n_samples=2000, noise_scale=0.5, epochs=100,
               seeds=(0, 1, 2), observational_only=True, transpose_true=False):
    install_masking()
    results = {"masked": [], "unmasked": []}
    for seed in seeds:
        datasets, inter_sets, true_W, sem = make_data(
            n_nodes, n_samples, noise_scale, seed,
            observational_only=observational_only)
        for masked in (False, True):
            key = "masked" if masked else "unmasked"
            set_mask(masked)
            torch.manual_seed(seed)
            f = gumbelSoftMLP(n_nodes=n_nodes, lip_constant=0.9, n_hidden=1,
                              activation="tanh", graph_given=False)
            resb = iResBlock(f, n_power_series=5, neumann_grad=True,
                             grad_in_forward=False, centered=True)
            print(f"\n=== seed={seed} {key} ===")
            hist = train(resb, datasets, inter_sets, true_W, noise_scale,
                         epochs=epochs, seed=seed, transpose_true=transpose_true)
            results[key].append(dict(seed=seed, history=hist,
                                      final=hist[-1] if hist else {}))
    _summary(results)
    torch.save(results, "stage1_results.pt")
    print("saved -> stage1_results.pt")
    return results
    return results


def _summary(results):
    print("\n" + "=" * 70)
    print("STAGE 1 SUMMARY  (masked vs unmasked, final epoch, paired over seeds)")
    print("=" * 70)
    def final(cond, key):
        return np.array([r["final"].get(key, np.nan) for r in results[cond]])
    for name in ["val_nll", "shd", "auroc", "auprc", "neu_ratio", "k1_var"]:
        u, m = final("unmasked", name), final("masked", name)
        print(f"  {name:10s}: unmasked={np.nanmean(u):.4f}  masked={np.nanmean(m):.4f}  "
              f"diff={np.nanmean(m-u):+.4f}")
    print("=" * 70)


if __name__ == "__main__":
    # Stage 1: observational only. Check AUROC>0.5 on first run; flip transpose_true if not.
    run_stage1(n_nodes=10, n_samples=2000, noise_scale=0.5, epochs=100,
               seeds=(0, 1, 2), observational_only=True, transpose_true=False)
