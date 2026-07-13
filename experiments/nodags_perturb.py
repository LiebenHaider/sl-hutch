"""
nodags_perturb.py  --  clean NODAGS model on real Perturb-CITE-seq (NLL + MAE)
==============================================================================

Runs the CLEAN NODAGS model (iResBlock(gumbelSoftMLP), no confounders, no root
solver) on real Perturb-CITE-seq data, masked vs unmasked, matched splits.

Purpose: DCCD-CONF showed a small NLL cost from masking on this data. If the
CLEAN model shows NO cost on the SAME data, the cost is attributable to DCCD's
confounder/root machinery, not the mechanism. This closes that argument on real
data.

Metrics (no ground-truth graph -> no SHD/AUROC/AUPRC):
  - held-out NLL (per-observed-gene, same convention as the DCCD runs)
  - MAE of the predicted interventional conditional mean (NODAGS's own metric:
    predictConditionalMean vs empirical held-out mean)

No mechanism/variance logging (already established).

Run IN YOUR REPO. EDIT import paths.
"""

import os
import random
import numpy as np
import torch

from functions import gumbelSoftMLP
from resblock import iResBlock
import resblock as resblock_mod
from structuralModels import standard_normal_logprob

from nodags_masked_estimators import (basic_logdet_estimator_masked,
                                      neumann_logdet_estimator_masked)


# ---- masking injection (same pattern as stage 1/2) ----
_MASK = False
def _basic(g, x, nps, ve, cf, tr):
    return basic_logdet_estimator_masked(g, x, nps, ve, cf, tr, mask_structural_zero=_MASK)
def _neumann(g, x, nps, ve, cf, tr):
    return neumann_logdet_estimator_masked(g, x, nps, ve, cf, tr, mask_structural_zero=_MASK)
def install_masking():
    resblock_mod.basic_logdet_estimator = _basic
    resblock_mod.neumann_logdet_estimator = _neumann
def set_mask(flag):
    global _MASK; _MASK = flag


# ---- Perturb-seq loader, matched seeded splits (same as DCCD runs) ----
def load_perturb_seq(data_dir, condition, n_genes=61, n_valid=6, split_seed=0):
    cdir = os.path.join(data_dir, condition)
    train = [np.load(os.path.join(cdir, "training_data", f"dataset-{i}.npy")) for i in range(55)]
    val = [np.load(os.path.join(cdir, "validation_data", f"dataset-{i}.npy")) for i in range(6)]
    tot = [d - d.mean(axis=0) for d in (train + val)]
    genes = list(range(n_genes))
    datasets = [tot[i][:, genes] for i in genes]
    inters = [[i] for i in range(len(datasets))]
    combined = list(zip(inters, datasets))
    random.Random(split_seed).shuffle(combined)
    inters, datasets = zip(*combined)
    tr_i, tr_d = inters[:-n_valid], datasets[:-n_valid]
    va_i, va_d = inters[-n_valid:], datasets[-n_valid:]
    return (list(tr_d), list(tr_i)), (list(va_d), list(va_i))


# ---- NLL (per-observed-gene) ----
def dataset_nll(resb, data_np, intervention_set, noise_scale, device="cpu"):
    resb.eval()
    x = torch.tensor(data_np, dtype=torch.float, device=device)
    n = x.shape[1]
    observed = np.setdiff1d(np.arange(n), intervention_set if intervention_set[0] is not None else [])
    e, logdetgrad = resb(x, intervention_set, logdet=True, neumann_grad=False)
    logpe = standard_normal_logprob(e[:, observed], noise_scale=noise_scale).sum(1)
    logpx = logpe + logdetgrad.view(-1)
    return (-logpx.mean().item()) / len(observed)


# ---- MAE via NODAGS's predictConditionalMean definition ----
def _pred_cond_mean(resb, dataset, intervention_set, device="cpu"):
    noise_scale = np.diag(np.exp(resb.var.detach().cpu().numpy()))
    latent = np.random.randn(dataset.shape[0], dataset.shape[1]) @ noise_scale
    latent = torch.tensor(latent).float().to(device)
    x_init = torch.tensor(dataset).float().to(device)
    x = resb.predict_from_latent(latent, intervention_set=intervention_set,
                                 init_provided=True, x_init=dataset)
    return x.detach().cpu().numpy().mean(axis=0)

def conditional_mean_mae(resb, val_datasets, val_inters, device="cpu"):
    resb.eval()
    pred = [_pred_cond_mean(resb, d, s, device) for d, s in zip(val_datasets, val_inters)]
    gt = [d.mean(axis=0) for d in val_datasets]
    return float(np.mean([np.abs(g - p) for g, p in zip(gt, pred)]))


# ---- train, logging NLL per epoch + final NLL/MAE ----
def train(resb, train_d, train_i, val_d, val_i, noise_scale, epochs=100, lr=1e-3,
          batch_size=256, measure_every=1, seed=0, device="cpu"):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(resb.parameters(), lr=lr)
    n = train_d[0].shape[1]
    set_tensors = [(torch.tensor(d, dtype=torch.float).to(device), s) for d, s in zip(train_d, train_i)]
    history = []
    for epoch in range(epochs):
        resb.train()
        ep_loss, nb = 0.0, 0
        for si in np.random.permutation(len(set_tensors)):
            x, s = set_tensors[si]
            x = x.to(device)
            perm = torch.randperm(len(x))
            for b in range(0, len(x) - batch_size + 1, batch_size):
                xb = x[perm[b:b+batch_size]]
                opt.zero_grad()
                e, logdetgrad = resb(xb, s, logdet=True, neumann_grad=True)
                observed = np.setdiff1d(np.arange(n), s if s[0] is not None else [])
                logpe = standard_normal_logprob(e[:, observed], noise_scale=noise_scale).sum(1)
                loss = -(logpe + logdetgrad.view(-1)).mean()
                loss.backward(); opt.step()
                for m in resb.f.modules():
                    if hasattr(m, "compute_weight"):
                        m.compute_weight(update=True, n_iterations=5)
                ep_loss += loss.item(); nb += 1
        if epoch % measure_every == 0:
            nll = float(np.mean([dataset_nll(resb, val_d[i], val_i[i], noise_scale, device)
                                 for i in range(len(val_d))]))
            history.append({"epoch": epoch, "val_nll": nll})
            print(f"  ep {epoch:3d} | train_loss={ep_loss/max(nb,1):.3f} | val_nll={nll:.4f}")
    mae = conditional_mean_mae(resb, val_d, val_i, device=device)
    return history, history[-1]["val_nll"] if history else float("nan"), mae


def run(data_dir, conditions=("cocult", "control", "ifn"), seeds=(0,1,2,3,4),
        n_genes=61, noise_scale=0.5, epochs=100):
    install_masking()
    results = {}   # results[cond][key] = list of dicts per seed
    for cond in conditions:
        results[cond] = {"masked": [], "unmasked": []}
        for seed in seeds:
            (tr_d, tr_i), (va_d, va_i) = load_perturb_seq(data_dir, cond,
                                                          n_genes=n_genes, split_seed=seed)
            for masked in (False, True):
                key = "masked" if masked else "unmasked"
                set_mask(masked); torch.manual_seed(seed)
                f = gumbelSoftMLP(n_nodes=n_genes, lip_constant=0.9, n_hidden=1,
                                  activation="tanh", graph_given=False)
                resb = iResBlock(f, n_power_series=5, neumann_grad=True,
                                 grad_in_forward=False, centered=True)
                print(f"\n=== {cond} seed={seed} {key} ===")
                hist, final_nll, mae = train(resb, tr_d, tr_i, va_d, va_i,
                                             noise_scale, epochs=epochs, seed=seed)
                results[cond][key].append(dict(seed=seed, history=hist,
                                               final_nll=final_nll, mae=mae))
    torch.save(results, "perturb_results.pt")
    print("\nsaved -> perturb_results.pt")
    _summary(results)
    return results


def _summary(results):
    print("\n" + "=" * 66)
    print("PERTURB-SEQ (clean NODAGS)  masked vs unmasked, paired")
    print("=" * 66)
    for cond in results:
        for metric in ["final_nll", "mae"]:
            u = np.array([r[metric] for r in results[cond]["unmasked"]])
            m = np.array([r[metric] for r in results[cond]["masked"]])
            d = m - u
            print(f"  {cond:8s} {metric:9s}: un={u.mean():.4f} ma={m.mean():.4f} "
                  f"diff={d.mean():+.4f} +/- {d.std():.4f}")
    print("=" * 66)


if __name__ == "__main__":
    run(data_dir="perturb-cite-seq",
        conditions=("cocult", "control", "ifn"),
        seeds=(0,1,2,3,4), n_genes=61, epochs=100)
