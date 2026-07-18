"""
nodags_gradcheck.py
===================
"""

import os
import numpy as np
import torch

from functions import gumbelSoftMLP
from nodags_masked_estimators import neumann_logdet_estimator_masked

def load_small(data_dir, condition, n_genes=8, seed=0):
    cdir = os.path.join(data_dir, condition)
    train = [np.load(os.path.join(cdir, "training_data", f"dataset-{i}.npy"))
             for i in range(55)]
    val = [np.load(os.path.join(cdir, "validation_data", f"dataset-{i}.npy"))
           for i in range(6)]
    tot = train + val
    tot = [d - d.mean(axis=0) for d in tot]
    genes = list(range(n_genes))
    datasets = [tot[i][:, genes] for i in genes]          # n_genes datasets, n_genes cols
    interventions = [[i] for i in range(len(datasets))]
    return datasets, interventions


def exact_logdet_grad(nnet_x, x, mask):
    x = x.clone().requires_grad_(True)
    n = x.shape[1]
    g = nnet_x(x) * mask                     # interventional masking
    rows = []
    for i in range(n):
        gi = g[:, i].sum()
        rows.append(torch.autograd.grad(gi, x, create_graph=True)[0])
    J = torch.stack(rows, dim=1)
    I = torch.eye(n, device=x.device).expand_as(J)
    logdet = torch.logdet(I + J).sum()
    params = [p for p in nnet_x.parameters() if p.requires_grad]
    grads = torch.autograd.grad(logdet, params, allow_unused=True)
    return _flat(grads, params), J.detach()


def _flat(grads, params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g, p in zip(grads, params)])


def estimator_grad(nnet_x, x, mask, K, vareps, coeff_fn, mask_seed):
    x = x.clone().requires_grad_(True)
    g = nnet_x(x) * mask                     # sa,e interventional masking
    S = neumann_logdet_estimator_masked(
        g, x, K, vareps, coeff_fn, training=True, mask_structural_zero=mask_seed,
    ).sum()
    params = [p for p in nnet_x.parameters() if p.requires_grad]
    grads = torch.autograd.grad(S, params, allow_unused=True)
    return _flat(grads, params)


def freeze_gumbel(nnet_x, bs):
    with torch.no_grad():
        frozen = nnet_x.gumbel_soft_layer(bs)
    orig = nnet_x.gumbel_soft_layer.forward
    nnet_x.gumbel_soft_layer.forward = lambda _bs: frozen
    return orig


def run(data_dir="perturb-cite-seq", condition="cocult",
        n_genes=8, n_probes=6000, K=5, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    datasets, interventions = load_small(data_dir, condition, n_genes=n_genes, seed=seed)

    nnet_x = gumbelSoftMLP(n_nodes=n_genes, lip_constant=0.9,
                           activation="tanh", graph_given=False)
    nnet_x.eval()
    coeff_fn = lambda k: 1.0

    print("=" * 70)
    print(f"INTERVENTIONAL-MASK GRADCHECK  (real {condition}, genes={n_genes}, "
          f"probes={n_probes})")
    print("=" * 70)

    test_targets = [None, [0], [3]]

    for tg in test_targets:
        ds = datasets[0] if tg is None else datasets[tg[0]]
        x = torch.tensor(ds[:64], dtype=torch.float)
        mask = torch.ones_like(x)
        if tg is not None:
            mask[:, tg] = 0                  # interventional mask: zero the target row(s)
        n_obs = int((mask[0] == 1).sum().item())

        orig = freeze_gumbel(nnet_x, x.shape[0])
        try:
            exact, J = exact_logdet_grad(nnet_x, x, mask)
            diagmax = J.diagonal(dim1=-2, dim2=-1).abs().max().item()

            def avg(mask_seed):
                acc = None
                for _ in range(n_probes):
                    v = (torch.randint(0, 2, x.shape).float() * 2 - 1)
                    g = estimator_grad(nnet_x, x, mask, K, v, coeff_fn, mask_seed)
                    acc = g if acc is None else acc + g
                return acc / n_probes

            un = avg(False)
            ma = avg(True)
            rel_un = (un - exact).norm().item() / (exact.norm().item() + 1e-12)
            rel_ma = (ma - exact).norm().item() / (exact.norm().item() + 1e-12)
        finally:
            nnet_x.gumbel_soft_layer.forward = orig

        label = "observational" if tg is None else f"intervene {tg}"
        print(f"\n[{label}]  n_observed={n_obs}  max|J_ii|={diagmax:.2e}")
        print(f"   unmasked vs exact = {rel_un:.4f}")
        print(f"   masked   vs exact = {rel_ma:.4f}")

if __name__ == "__main__":
    run()