"""
nodags_plots.py  --  publication figures for obs and int synthetic experiments
==============================================================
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
    """mean/std over seeds of a per-epoch metric.

    Epochs where the metric wasn't measured for any seed (e.g. mechanism
    metrics only computed every mech_measure_every epochs) come back as
    all-NaN for that epoch and are dropped here -- otherwise matplotlib
    breaks the line at every NaN, making coarsely-measured metrics look
    sparse/gappy instead of a smooth trajectory over the epochs where
    they actually were measured.
    """
    per_epoch = {}
    for r in results[cond]:
        for h in r["history"]:
            per_epoch.setdefault(h["epoch"], []).append(h.get(key, np.nan))
    ep = sorted(per_epoch)
    mean = np.array([np.nanmean(per_epoch[e]) for e in ep])
    std = np.array([np.nanstd(per_epoch[e]) for e in ep])
    ep = np.array(ep)
    valid = ~np.isnan(mean)
    return ep[valid], mean[valid], std[valid]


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


def fig_downstream(results, save=None):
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

def fig_complete(results, title="NODAGS-Flows", save=None):
    """Four panels: (a) variance ratio -- value AND gradient, both estimators;
    (b) held-out NLL trajectory; (c) edge AUPRC trajectory; (d) paired final
    differences (masked - unmasked) across the headline metrics, including
    the new gradient-variance ratios. Uses the value/gradient key names from
    mechanism_metrics_fixed.py (neu_val_ratio, neu_grad_ratio, basic_val_ratio,
    basic_grad_ratio, val_nll, auprc)."""
    results = _load(results)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    pal = sns.color_palette("colorblind")
    c_un, c_ma = pal[2], pal[3]
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))

    # (a) variance ratio: value vs gradient, both estimators, same panel.
    # Solid = gradient variance (the quantity that matters for training),
    # dashed = value variance (the original, now clearly relabeled quantity).
    # Colors distinguish estimator (neumann vs basic), matching pal[0]/pal[1]
    # used for these two estimators elsewhere in the module.
    ep, m, s = _traj(results, "unmasked", "neu_grad_ratio")
    _band(ax[0][0], ep, m, s, pal[0], "neumann (gradient)")
    ep, m, s = _traj(results, "unmasked", "basic_grad_ratio")
    _band(ax[0][0], ep, m, s, pal[1], "basic (gradient)")
    ep, m, s = _traj(results, "unmasked", "neu_val_ratio")
    ax[0][0].plot(ep, m, color=pal[0], lw=2, ls="--", alpha=0.7, label="neumann (value)")
    ep, m, s = _traj(results, "unmasked", "basic_val_ratio")
    ax[0][0].plot(ep, m, color=pal[1], lw=2, ls="--", alpha=0.7, label="basic (value)")
    ax[0][0].axhline(1, color="k", ls="--", lw=1)
    ax[0][0].set_title(f"{title}: variance ratio, value vs gradient (unmasked/masked)",
                       loc="left", fontweight="bold")
    ax[0][0].set_xlabel("epoch"); ax[0][0].set_ylabel("variance ratio")
    ax[0][0].legend(frameon=True, fontsize=8)

    # (b) NLL trajectory
    ep, m, s = _traj(results, "unmasked", "val_nll"); _band(ax[0][1], ep, m, s, c_un, "unmasked")
    ep, m, s = _traj(results, "masked", "val_nll");   _band(ax[0][1], ep, m, s, c_ma, "masked")
    ax[0][1].set_title("Held-out NLL (lower better)", loc="left", fontweight="bold")
    ax[0][1].set_xlabel("epoch"); ax[0][1].set_ylabel("NLL"); ax[0][1].legend(frameon=True)

    # (c) AUPRC trajectory
    ep, m, s = _traj(results, "unmasked", "auprc"); _band(ax[1][0], ep, m, s, c_un, "unmasked")
    ep, m, s = _traj(results, "masked", "auprc");   _band(ax[1][0], ep, m, s, c_ma, "masked")
    ax[1][0].set_title("Edge AUPRC (higher better)", loc="left", fontweight="bold")
    ax[1][0].set_xlabel("epoch"); ax[1][0].set_ylabel("AUPRC"); ax[1][0].legend(frameon=True)

    # (d) paired final differences (masked - unmasked), same style as fig_summary_bar,
    # inlined into a subplot; includes the new gradient-ratio metrics alongside
    # the downstream metrics so the reviewer sees everything in one place.
    metrics = ["val_nll", "auroc", "auprc", "neu_grad_ratio", "basic_grad_ratio"]
    xs = np.arange(len(metrics))
    diffs, errs = [], []
    for mkey in metrics:
        u = np.array([r["final"].get(mkey, np.nan) for r in results["unmasked"]])
        m_ = np.array([r["final"].get(mkey, np.nan) for r in results["masked"]])
        d = m_ - u
        diffs.append(np.nanmean(d)); errs.append(np.nanstd(d))
    ax[1][1].bar(xs, diffs, 0.5, yerr=errs, capsize=4, color=pal[4], alpha=0.85)
    ax[1][1].axhline(0, color="k", lw=1)
    ax[1][1].set_xticks(xs)
    ax[1][1].set_xticklabels(metrics, rotation=30, ha="right", fontsize=8)
    ax[1][1].set_ylabel("masked - unmasked")
    ax[1][1].set_title("Paired effect of masking (final epoch)", loc="left", fontweight="bold")

    plt.tight_layout()
    if save: plt.savefig(save, dpi=300)
    plt.show(); plt.close()


def fig_decomposition(results, save=None):
    """Mechanism behind the variance reduction (reviewers 1 and 3).

    (a) Var[X] of the masked-out term: measured vs predicted by the theorem
        (||J||_F^2 + Tr(J^2), batch-corrected), over training.
    (b) Cov[X,Y] of the masked-out term with the retained terms: measured vs
        predicted, basic and Neumann (symlog axis, the sign is meaningful).
    (c) Where the reduction comes from, at the final epoch: Var[X] and 2Cov[X,Y]
        as fractions of the UNMASKED variance. The two bars sum to
        1 - 1/ratio. Value level and gradient level, both estimators.
    (d) Per-order covariances Cov(H_1, H_m), m = 2..K, measured vs predicted
        (final epoch, mean +/- std over seeds).

    Everything is taken from the unmasked runs, as in fig_complete: both
    conditions evaluate the same diagnostic at their own converged Jacobian.
    Measured values use n_probes probes, so a single measured Var carries a
    relative sampling error of about sqrt(2 / (n_probes - 1)) (~12% at 128).
    """
    results = _load(results)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    pal = sns.color_palette("colorblind")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    # (a) Var[X]: predicted vs measured
    ep, m, s = _traj(results, "unmasked", "k1_val_var")
    ax[0].plot(ep, m, color=pal[4], lw=2, label="measured")
    ax[0].fill_between(ep, np.maximum(m - s, 1e-30), m + s, color=pal[4], alpha=0.2)
    ep, m, s = _traj(results, "unmasked", "k1_val_var_pred")
    ax[0].plot(ep, m, color=pal[2], lw=2, ls="--", label="predicted (theorem)")
    ax[0].fill_between(ep, np.maximum(m - s, 1e-30), m + s, color=pal[2], alpha=0.2)
    ax[0].set_yscale("log")
    ax[0].set_title("(a) Variance (predicted vs measured)", loc="left", fontweight="bold")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("Var"); ax[0].legend(frameon=True)

    # (b) Cov[X, Y]: predicted vs measured, both estimators
    vals = []
    for est, col, lab in [("basic", pal[0], "basic"), ("neu", pal[1], "neumann")]:
        ep, m, s = _traj(results, "unmasked", f"{est}_val_cov")
        _band(ax[1], ep, m, s, col, f"{lab} measured"); vals.append(np.abs(m))
        ep, m, s = _traj(results, "unmasked", f"{est}_val_cov_pred")
        ax[1].plot(ep, m, color=col, lw=2, ls="--", label=f"{lab} predicted"); vals.append(np.abs(m))
    allv = np.concatenate([v for v in vals if len(v)]) if vals else np.array([1.0])
    thr = max(float(np.nanmax(allv)) * 1e-2, 1e-12) if allv.size else 1e-12
    ax[1].set_yscale("symlog", linthresh=thr)
    ax[1].axhline(0, color="k", ls="--", lw=1)
    ax[1].set_title("(b) Covariance (predicted vs measured)", loc="left", fontweight="bold")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("Cov"); ax[1].legend(frameon=True, fontsize=8)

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
    fig_mechanism("scout_int_results.pt", title="NODAGS-Flows", save="fig_mech_int.pdf")
    # fig_downstream("scout_int_results.pt", title="NODAGS-Flows", save="fig_down_int.pdf")
    fig_complete("scout_int_results.pt", title="NODAGS-Flows", save="fig_complete_int.pdf")
    fig_decomposition("scout_int_results.pt", save="fig_decomp_scout.pdf")
    # fig_summary_bar("scout_int_results.pt", "synth_int_results.pt", save="fig_summary.pdf")
    pass