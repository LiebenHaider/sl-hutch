"""
scout_obs.py
============

install_masking / set_mask / make_data / edge_metrics / dataset_nll for the
second-baseline model (models.scout_resblock.iResBlock, soft interventions,
learned intervention mask via GumbelIntervWeight). Mirrors nodags_obs.py's
structure for the NODAGS model.

ASSUMPTION FLAGGED FOR CONFIRMATION: import path for the masking patch is
`models.scout_resblock` (matching Document 14's
`from models.scout_resblock import iResBlock`). You said you'd confirm the
exact path yourself -- update MODULE_PATH below if it differs.
"""

import numpy as np
import torch
import importlib

from scout_resblock import iResBlock
from scout_functions_softinterventions import gumbelSoftMLP
from generateDataset_softinterventions import Dataset

from masked_estimators import (basic_logdet_estimator_masked,
                                      neumann_logdet_estimator_masked)

_MASK = False
MODULE_PATH = "scout_resblock"


def _basic(g, x, nps, ve, cf, tr):
    return basic_logdet_estimator_masked(g, x, nps, ve, cf, tr, mask_structural_zero=_MASK)


def _neumann(g, x, nps, ve, cf, tr):
    return neumann_logdet_estimator_masked(g, x, nps, ve, cf, tr, mask_structural_zero=_MASK)


def install_masking():
    """Patch basic_logdet_estimator/neumann_logdet_estimator inside the
    scout_resblock module (NOT nodags' own resblock module -- that was the
    earlier bug we caught: patching the wrong module silently no-ops the
    mask)."""
    resblock_mod = importlib.import_module(MODULE_PATH)
    resblock_mod.basic_logdet_estimator = _basic
    resblock_mod.neumann_logdet_estimator = _neumann


def set_mask(flag):
    global _MASK
    _MASK = flag


def make_data(n_nodes, n_samples, noise_scale, seed, n_experiments=None,
              include_observational=True, device="cpu"):
    """Soft-intervention data generator wrapping Document 16's Dataset class.

    ASSUMPTION FLAGGED FOR CONFIRMATION: whether "observational" is its own
    regime (index 0, mask all-ones) alongside the n_nodes per-node
    intervention regimes, or whether the model only ever sees the n_nodes
    per-node regimes with no separate observational one. This affects
    total_exp (must match GumbelIntervWeight's row count) and therefore
    which `regime` index mechanism_metrics_scout.py should freeze at for
    the "observational" measurement discussed earlier. Defaults to
    including observational as regime 0 (matching the NODAGS convention),
    but VERIFY this against how compute_loss's exp_id is actually used in
    whatever the real experiment scripts do -- get this wrong and every
    regime index downstream is silently off-by-one.

    Returns:
        datasets: list of np arrays, one per regime
        inter_sets: list of intervention target lists, one per regime
                    ([None] for observational, [node_idx] otherwise)
        true_W: ground-truth adjacency (n_nodes x n_nodes)
        dataset_gen: the Dataset instance (for anything else you need,
                     e.g. dataset_gen.gen_model)
    """
    np.random.seed(seed); torch.manual_seed(seed)

    dataset_gen = Dataset(n_nodes=n_nodes, expected_density=2, n_samples=n_samples,
                          n_experiments=n_nodes, mode='indiv-node', sem_type='nnl',
                          noise_scale=noise_scale, enforce_dag=False, contractive=True)
    per_node_datasets = dataset_gen.generate(interventions=True)  # list, one per node target
    inter_sets = [list(t) for t in dataset_gen.targets]  # [[0], [1], ..., [n-1]]

    if include_observational:
        obs_dataset = dataset_gen.generate(interventions=False)[0]  # [None]-intervention data
        datasets = [obs_dataset] + per_node_datasets
        inter_sets = [[None]] + inter_sets
    else:
        datasets = per_node_datasets

    true_W = dataset_gen.get_adjacency()
    return datasets, inter_sets, true_W, dataset_gen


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


def dataset_nll(resb, data_np, regime, n_nodes):
    """Per-dimension NLL for one regime's data, via the model's own forward
    (uses its per-node RealNVP noise flows, NOT a fixed Gaussian -- this
    model's likelihood genuinely differs from NODAGS's here, so we can't
    reuse standard_normal_logprob)."""
    resb.eval()
    x = torch.tensor(data_np, dtype=torch.float)
    exp_id = torch.full((x.shape[0],), int(regime), dtype=torch.long)
    with torch.no_grad():
        z, logdetgrad, logdet_per_sample = resb(x, logdet=True, neumann_grad=False, exp_id=exp_id)
        logpz = _standard_normal_logprob(z).sum(1)
        logpx = logpz + logdet_per_sample + logdetgrad.view(-1)
    return (-logpx.mean().item()) / n_nodes


def _standard_normal_logprob(z):
    import math
    logZ = -0.5 * math.log(2 * math.pi)
    return logZ - z.pow(2) / 2