"""
scout_stage2.py -- Stage 2 equivalent for the second-baseline model
====================================================================

Mirrors nodags_stage2.py's structure (masked vs unmasked, paired over
seeds), adapted for models.scout_resblock.iResBlock: three-value forward
(z_full, logdetgrad, logdet_per_sample), learned intervention mask
(learn_interv=True, unknown_intervention=True, matching what you
confirmed is actually used), dual f/f_i mechanism networks (gst-mlp),
and the compute_loss-style likelihood (per-node RealNVP noise flows,
NOT a fixed Gaussian -- see Document 14's compute_loss).

ASSUMPTIONS FLAGGED FOR CONFIRMATION (same ones as scout_obs.py):
  - MODULE_PATH in scout_obs.py for the masking patch.
  - include_observational / regime indexing in make_data.
Both will surface immediately as wrong results (masked == unmasked, or
mismatched regime) if incorrect -- check first-epoch output before
trusting a full run.
"""

import math
import numpy as np
import torch

from scout_obs import (install_masking, set_mask, make_data, edge_metrics,
                       dataset_nll, iResBlock)
from scout_functions_softinterventions import gumbelSoftMLP
from mechanism_metrics_scout import mechanism_metrics


def _standard_normal_logprob(z):
    logZ = -0.5 * math.log(2 * math.pi)
    return logZ - z.pow(2) / 2


def train_interventional(resb, datasets, inter_sets, true_W, n_nodes,
                         epochs=100, lr=1e-3, batch_size=256, measure_every=1,
                         mech_measure_every=10, n_probes=128, seed=0,
                         obs_regime=0, transpose_true=False):
    """Train across all regimes. obs_regime: which regime index
    mechanism_metrics should freeze at for the coarse measurement
    (see make_data's include_observational assumption)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(resb.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        resb.train()
        ep_loss, ep_gnorm, nb = 0.0, 0.0, 0
        for regime, (ds, iset) in enumerate(zip(datasets, inter_sets)):
            X = ds.astype(np.float32)
            perm = np.random.permutation(len(X))
            for b in range(0, len(X) - batch_size + 1, batch_size):
                xb = torch.tensor(X[perm[b:b+batch_size]])
                exp_id = torch.full((xb.shape[0],), regime, dtype=torch.long)
                opt.zero_grad()
                # learn_interv=True, unknown_intervention=True -> intervention_mask=None,
                # model infers it via trained_interv(exp_id) internally
                z, logdetgrad, logdet_per_sample = resb(
                    xb, intervention_mask=None, logdet=True,
                    neumann_grad=True, exp_id=exp_id)
                logpz = _standard_normal_logprob(z).sum(1)
                logpx = logpz + logdet_per_sample + logdetgrad.view(-1)
                loss = -logpx.mean()
                loss.backward()
                gtot = torch.sqrt(sum((p.grad**2).sum() for p in resb.parameters()
                                      if p.grad is not None))
                opt.step()
                for m in list(resb.f.modules()) + list(resb.f_i.modules()):
                    if hasattr(m, "compute_weight"):
                        m.compute_weight(update=True, n_iterations=5)
                ep_loss += loss.item(); ep_gnorm += gtot.item(); nb += 1
        ep_loss /= max(nb, 1); ep_gnorm /= max(nb, 1)

        if epoch % measure_every == 0:
            rec = {"epoch": epoch, "train_loss": ep_loss, "grad_norm": ep_gnorm}

            do_mech = (epoch % mech_measure_every == 0) or (epoch == epochs - 1)
            if do_mech:
                xm = torch.tensor(datasets[obs_regime][:batch_size].astype(np.float32))
                rec.update(mechanism_metrics(resb, xm, regime=obs_regime, n_probes=n_probes))

            nlls = [dataset_nll(resb, datasets[r], r, n_nodes) for r in range(len(datasets))]
            rec["val_nll"] = float(np.mean(nlls))
            shd, au, ap, nt, nl = edge_metrics(resb.return_adjacency(), true_W,
                                               transpose_true=transpose_true)
            rec.update(dict(shd=shd, auroc=au, auprc=ap, n_true=nt, n_learned=nl))
            with torch.no_grad():
                rec["adj_commit"] = (resb.return_adjacency() - 0.5).abs().mean().item()
            history.append(rec)

            if do_mech:
                print(f"ep {epoch:3d} | loss={ep_loss:.3f} gnorm={ep_gnorm:.2e} "
                      f"| TrJ={rec['exact_TrJ']:+.1e} "
                      f"nval_ratio={rec['neu_val_ratio']:.1f} ngrad_ratio={rec['neu_grad_ratio']:.1f} "
                      f"shift(b/n)={rec['basic_shift']:+.1e}/{rec['neu_shift']:+.1e} "
                      f"| nll={rec['val_nll']:.3f} SHD={shd} AUROC={au:.3f} AUPRC={ap:.3f} "
                      f"| adj={rec['adj_commit']:.3f}")
            else:
                print(f"ep {epoch:3d} | loss={ep_loss:.3f} gnorm={ep_gnorm:.2e} "
                      f"| nll={rec['val_nll']:.3f} SHD={shd} AUROC={au:.3f} AUPRC={ap:.3f} "
                      f"| adj={rec['adj_commit']:.3f}")
    return history


def run_stage2(n_nodes=10, n_samples=2000, noise_scale=0.5, epochs=100,
               seeds=(0, 1, 2), transpose_true=False, include_observational=True):
    install_masking()
    results = {"masked": [], "unmasked": []}
    obs_regime = 0 if include_observational else None
    n_experiments = n_nodes + (1 if include_observational else 0)

    for seed in seeds:
        datasets, inter_sets, true_W, dataset_gen = make_data(
            n_nodes, n_samples, noise_scale, seed,
            include_observational=include_observational)
        for masked in (False, True):
            key = "masked" if masked else "unmasked"
            set_mask(masked)
            torch.manual_seed(seed)
            f = gumbelSoftMLP(n_nodes=n_nodes, lip_constant=0.9, n_hidden=1, activation="tanh")
            f_i = gumbelSoftMLP(n_nodes=n_nodes, lip_constant=0.9, n_hidden=1, activation="tanh")
            resb = iResBlock(f, f_i, n_power_series=5, neumann_grad=True,
                             grad_in_forward=False, centered=True,
                             total_exp=n_experiments, batch_size=256,
                             learn_interv=True,
                             experiment_specific_intervention_noise=False,
                             experiment_specific_intervention_mechanism=False)
            print(f"\n=== SCOUT STAGE 2 seed={seed} {key} ===")
            hist = train_interventional(resb, datasets, inter_sets, true_W, n_nodes,
                                        epochs=epochs, seed=seed,
                                        obs_regime=obs_regime if obs_regime is not None else 0,
                                        transpose_true=transpose_true)
            results[key].append(dict(seed=seed, history=hist,
                                      final=hist[-1] if hist else {}))
    _summary(results)
    torch.save(results, "scout_int_results.pt")
    print("saved -> scout_int_results.pt")
    return results


def _summary(results):
    print("\n" + "=" * 70)
    print("SCOUT STAGE 2 SUMMARY  masked vs unmasked, final, paired")
    print("=" * 70)
    def final(cond, key):
        return np.array([r["final"].get(key, np.nan) for r in results[cond]])
    for name in ["val_nll", "shd", "auroc", "auprc",
                 "neu_val_ratio", "neu_grad_ratio",
                 "basic_val_ratio", "basic_grad_ratio",
                 "k1_val_var"]:
        u, m = final("unmasked", name), final("masked", name)
        print(f"  {name:10s}: unmasked={np.nanmean(u):.4f}  masked={np.nanmean(m):.4f}  "
              f"diff={np.nanmean(m-u):+.4f} +/- {np.nanstd(m-u):.4f}")
    print("=" * 70)


if __name__ == "__main__":
    run_stage2(n_nodes=10, n_samples=2000, noise_scale=0.5, epochs=100,
               seeds=(0, 1, 2), transpose_true=False)