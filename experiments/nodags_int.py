"""
nodags_stage2.py  --  Stage 2: NODAGS controlled experiment WITH interventions
==============================================================================
"""

import numpy as np
import torch

from nodags_obs import (install_masking, set_mask, make_data, edge_metrics,
                           dataset_nll, gumbelSoftMLP, iResBlock,
                           standard_normal_logprob)
from mechanism_metrics_gradient import mechanism_metrics  # value AND gradient variance, correctly separated


def train_interventional(resb, datasets, inter_sets, true_W, noise_scale,
                         epochs=100, lr=1e-3, batch_size=256, measure_every=1,
                         mech_measure_every=1, n_probes=128, seed=0,
                         transpose_true=False):
    """Train on all intervention sets, each batch masked by its intervention.

    measure_every: cadence (in epochs) for cheap logging (loss, NLL, SHD, ...).
    mech_measure_every: cadence for mechanism_metrics -- this is now much more
        expensive than before (real backprop through resb.f's parameters,
        128 probes x 2 estimators x 2 masking variants per call), so it runs
        on its own, coarser schedule. Always computed on the final epoch
        regardless of alignment, so hist[-1] (used by _summary) is complete.
    """
    torch.manual_seed(seed)
    opt = torch.optim.Adam(resb.parameters(), lr=lr)
    n = datasets[0].shape[1]
    history = []

    for epoch in range(epochs):
        resb.train()
        ep_loss, ep_gnorm, nb = 0.0, 0.0, 0
        # iterate over intervention sets, like their native training
        for ds, iset in zip(datasets, inter_sets):
            X = ds.astype(np.float32)
            perm = np.random.permutation(len(X))
            for b in range(0, len(X) - batch_size + 1, batch_size):
                xb = torch.tensor(X[perm[b:b+batch_size]])
                opt.zero_grad()
                e, logdetgrad = resb(xb, iset, logdet=True, neumann_grad=True)
                observed = np.setdiff1d(np.arange(n),
                                        iset if iset[0] is not None else [])
                logpe = standard_normal_logprob(e[:, observed], noise_scale=noise_scale).sum(1)
                logpx = logpe + logdetgrad.view(-1)
                loss = -logpx.mean()
                loss.backward()
                gtot = torch.sqrt(sum((p.grad**2).sum() for p in resb.parameters()
                                      if p.grad is not None))
                opt.step()
                for m in resb.f.modules():
                    if hasattr(m, "compute_weight"):
                        m.compute_weight(update=True, n_iterations=5)
                ep_loss += loss.item(); ep_gnorm += gtot.item(); nb += 1
        ep_loss /= max(nb, 1); ep_gnorm /= max(nb, 1)

        if epoch % measure_every == 0:
            rec = {"epoch": epoch, "train_loss": ep_loss, "grad_norm": ep_gnorm}

            do_mech = (epoch % mech_measure_every == 0) or (epoch == epochs - 1)
            if do_mech:
                # mechanism at frozen observational J -- expensive, coarser cadence
                xm = torch.tensor(datasets[0][:batch_size].astype(np.float32))
                rec.update(mechanism_metrics(resb, xm, n_probes=n_probes))

            nlls = [dataset_nll(resb, datasets[i], inter_sets[i], noise_scale)
                    for i in range(len(datasets))]
            rec["val_nll"] = float(np.mean(nlls))
            shd, au, ap, nt, nl = edge_metrics(resb.f.get_w_adj(), true_W,
                                               transpose_true=transpose_true)
            rec.update(dict(shd=shd, auroc=au, auprc=ap, n_true=nt, n_learned=nl))
            with torch.no_grad():
                rec["adj_commit"] = (resb.f.get_w_adj() - 0.5).abs().mean().item()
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
               seeds=(0, 1, 2), n_interventions=None, transpose_true=False):
    install_masking()
    results = {"masked": [], "unmasked": []}
    for seed in seeds:
        datasets, inter_sets, true_W, sem = make_data(
            n_nodes, n_samples, noise_scale, seed,
            observational_only=False, n_interventions=n_interventions)
        for masked in (False, True):
            key = "masked" if masked else "unmasked"
            set_mask(masked)
            torch.manual_seed(seed)
            f = gumbelSoftMLP(n_nodes=n_nodes, lip_constant=0.9, n_hidden=1,
                              activation="tanh", graph_given=False)
            resb = iResBlock(f, n_power_series=5, neumann_grad=True,
                             grad_in_forward=False, centered=True)
            print(f"\n=== STAGE 2 seed={seed} {key} ===")
            hist = train_interventional(resb, datasets, inter_sets, true_W,
                                        noise_scale, epochs=epochs, seed=seed,
                                        transpose_true=transpose_true)
            results[key].append(dict(seed=seed, history=hist,
                                      final=hist[-1] if hist else {}))
    _summary(results)
    # save for plotting
    torch.save(results, "synth_int_results.pt")
    print("saved -> synth_int_results.pt")
    return results


def _summary(results):
    print("\n" + "=" * 70)
    print("STAGE 2 SUMMARY (interventional)  masked vs unmasked, final, paired")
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