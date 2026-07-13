"""
nodags_plots.py  --  publication figures for Stage 1 & Stage 2
==============================================================

Produces:
  fig_mechanism   : variance ratio + Tr(J) over training (the mechanism holds)
  fig_downstream  : NLL and structure recovery (SHD/AUROC/AUPRC), masked vs unmasked
  fig_summary_bar : final paired differences across metrics, both stages

Load results saved by run_stage1/run_stage2 (torch.save). Pass the dict or a path.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns


def _load(res):
    if isinstance(res, str):
        return torch.load(res, weights_only=False)
    return res


def _traj(results, cond, key):
    """mean/std over seeds of a per-epoch metric."""
    per_epoch = {}
    for r in results[cond]:
        for h in r["history"]:
            per_epoch.setdefault(h["epoch"], []).append(h.get(key, np.nan))
    ep = sorted(per_epoch)
    mean = np.array([np.nanmean(per_epoch[e]) for e in ep])
    std = np.array([np.nanstd(per_epoch[e]) for e in ep])
    return np.array(ep), mean, std


def _band(ax, ep, m, s, color, label):
    ax.plot(ep, m, color=color, lw=2, label=label)
    ax.fill_between(ep, m - s, m + s, color=color, alpha=0.2)


def fig_mechanism(results, title="Stage 1", save=None):
    results = _load(results)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    pal = sns.color_palette("colorblind")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))

    # variance ratio (neumann) masked-run and unmasked-run both report the ratio;
    # take the unmasked run's measured ratio (both measure same quantity at frozen J)
    ep, m, s = _traj(results, "unmasked", "neu_ratio")
    _band(ax[0], ep, m, s, pal[0], "neumann")
    ep, m, s = _traj(results, "unmasked", "basic_ratio")
    _band(ax[0], ep, m, s, pal[1], "basic")
    ax[0].axhline(1, color="k", ls="--", lw=1)
    ax[0].set_title(f"{title}: variance ratio (unmasked/masked)", loc="left", fontweight="bold")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("variance ratio"); ax[0].legend(frameon=True)

    # Tr(J) stays zero (structural zero holds)
    ep, m, s = _traj(results, "masked", "exact_TrJ")
    _band(ax[1], ep, m, s, pal[3], "masked")
    ep, m, s = _traj(results, "unmasked", "exact_TrJ")
    _band(ax[1], ep, m, s, pal[2], "unmasked")
    ax[1].axhline(0, color="k", ls="--", lw=1)
    ax[1].set_title(f"{title}: exact Tr(J) (structural zero)", loc="left", fontweight="bold")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("Tr(J)"); ax[1].legend(frameon=True)

    plt.tight_layout()
    if save: plt.savefig(save, dpi=300)
    plt.show(); plt.close()


def fig_downstream(results, title="Stage 1", save=None):
    results = _load(results)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    pal = sns.color_palette("colorblind")
    c_un, c_ma = pal[2], pal[3]
    fig, ax = plt.subplots(2, 2, figsize=(10, 5))

    for a, key, ttl, better in [(ax[0][0], "val_nll", "(a) Held-out NLL", "lower"),
                                (ax[0][1], "auroc", "(b) Edge AUROC", "higher"),
                                (ax[1][0], "auprc", "(c) Edge AUPRC", "higher")]:
        ep, m, s = _traj(results, "unmasked", key); _band(a, ep, m, s, c_un, "unmasked")
        ep, m, s = _traj(results, "masked", key);   _band(a, ep, m, s, c_ma, "masked")
        a.set_title(f"{ttl} ({better} better)", loc="left", fontweight="bold")
        a.set_xlabel("epoch"); a.legend(frameon=True)
    ax[0][0].set_ylabel("NLL"); ax[0][1].set_ylabel("AUROC"); ax[1][0].set_ylabel("AUPRC")

    ep, m, s = _traj(results, "unmasked", "neu_ratio")
    _band(ax[1][1], ep, m, s, pal[0], "neumann")
    ep, m, s = _traj(results, "unmasked", "basic_ratio")
    _band(ax[1][1], ep, m, s, pal[1], "basic")
    ax[1][1].axhline(1, color="k", ls="--", lw=1)
    ax[1][1].set_title(f"(d) Variance ratio (unmasked/masked)", loc="left", fontweight="bold")
    ax[1][1].set_xlabel("epoch"); ax[1][1].set_ylabel("variance ratio"); ax[1][1].legend(frameon=True)

    plt.tight_layout()
    if save: plt.savefig(save, dpi=300)
    plt.show(); plt.close()


def fig_summary_bar(stage1, stage2=None, save=None):
    """Final paired differences (masked - unmasked) across metrics."""
    # s1 = _load(stage1)
    # stages = [("Stage 1 (obs)", s1)]
    stages = []
    if stage2 is not None:
        stages.append(("Stage 2 (inter)", _load(stage2)))

    metrics = ["val_nll", "auroc", "auprc"]
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    pal = sns.color_palette("colorblind")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    width = 0.35
    xs = np.arange(len(metrics))
    for si, (name, res) in enumerate(stages):
        diffs, errs = [], []
        for mkey in metrics:
            u = np.array([r["final"].get(mkey, np.nan) for r in res["unmasked"]])
            m = np.array([r["final"].get(mkey, np.nan) for r in res["masked"]])
            d = m - u
            diffs.append(np.nanmean(d)); errs.append(np.nanstd(d))
        ax.bar(xs + si*width, diffs, width, yerr=errs, capsize=4,
               color=pal[si + 2], label=name, alpha=0.85)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(xs + width/2 if stage2 else xs)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("masked - unmasked")
    ax.set_title("Paired effect of masking (diff from zero = effect)",
                 loc="left", fontweight="bold")
    ax.legend(frameon=True)
    plt.tight_layout()
    if save: plt.savefig(save, dpi=300)
    plt.show(); plt.close()


if __name__ == "__main__":
    # example:
    fig_mechanism("stage2_results.pt", title="NODAGS-Flows", save="fig_mech_s2.pdf")
    fig_downstream("stage2_results.pt", title="NODAGS-Flows", save="fig_down_s2.pdf")
    fig_summary_bar("stage1_results.pt", "stage2_results.pt", save="fig_summary.pdf")
    pass
