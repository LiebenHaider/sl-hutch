"""
nodags_perturb_plot.py
=================================================================================

Aggregates perturb_results/{cond}_seed{s}_{masked|unmasked}.pt (one file per
SLURM submission) into:
  (1) cocult held-out NLL trajectory, masked vs unmasked (mean+/-std over seeds)
  (2) final held-out NLL box plot across all three conditions
  (3) MAE box plot across all three conditions

Usage:  python nodags_perturb_plot.py            # reads perturb_results/
"""

import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch


def load_cells(results_dir="perturb_results"):
    """Return nested dict: results[condition][masked|unmasked] = list of cell dicts."""
    out = {}
    for f in glob.glob(os.path.join(results_dir, "*.pt")):
        d = torch.load(f, weights_only=False)
        cond = d["condition"]; key = "masked" if d["masked"] else "unmasked"
        out.setdefault(cond, {"masked": [], "unmasked": []})[key].append(d)
    return out


def _traj(results, cond, key):
    per = {}
    for r in results[cond][key]:
        for h in r["history"]:
            per.setdefault(h["epoch"], []).append(h["val_nll"])
    ep = sorted(per)
    return (np.array(ep),
            np.array([np.mean(per[e]) for e in ep]),
            np.array([np.std(per[e]) for e in ep]))


def _box(ax, results, conditions, metric, c_un, c_ma):
    positions, data, colors, ticks = [], [], [], []
    width = 0.35
    condition_names = ["co-culture", "control", r"ifn-$\gamma$"]
    for i, cond in enumerate(conditions):
        u = [r[metric] for r in results[cond]["unmasked"]]
        m = [r[metric] for r in results[cond]["masked"]]
        positions += [i - width/2, i + width/2]
        data += [u, m]; colors += [c_un, c_ma]; ticks.append(i)
    bp = ax.boxplot(data, positions=positions, widths=width*0.9,
                    patch_artist=True, showmeans=True,
                    medianprops=dict(color="black"))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_xticks(ticks); ax.set_xticklabels(condition_names)
    ax.legend(handles=[Patch(facecolor=c_un, alpha=0.6, label="unmasked"),
                       Patch(facecolor=c_ma, alpha=0.6, label="masked")], frameon=True)


def make_figure(results_dir="perturb_results", trajectory_condition="cocult",
                save="fig_perturb.pdf"):
    results = load_cells(results_dir)
    conditions = sorted(results.keys())
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    pal = sns.color_palette("colorblind"); c_un, c_ma = pal[2], pal[4]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    for key, color, lab in [("unmasked", c_un, "unmasked"), ("masked", c_ma, "masked")]:
        ep, m, s = _traj(results, trajectory_condition, key)
        ax[0].plot(ep, m, color=color, lw=2, label=lab)
        ax[0].fill_between(ep, m - s, m + s, color=color, alpha=0.2)
    ax[0].set_title(f"a) Held-out NLL trajectory (co-culture)",
                    loc="left", fontweight="bold")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("val NLL"); ax[0].legend(frameon=True)

    _box(ax[1], results, conditions, "final_nll", c_un, c_ma)
    ax[1].set_title("b) Held-out NLL (final)", loc="left", fontweight="bold")
    ax[1].set_ylabel("val NLL")

    _box(ax[2], results, conditions, "mae", c_un, c_ma)
    ax[2].set_title("c) Interventional conditional-mean MAE", loc="left", fontweight="bold")
    ax[2].set_ylabel("MAE")

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300)
    plt.show(); plt.close()

    # also print paired summary
    print("=" * 60)
    for cond in conditions:
        for metric in ["final_nll", "mae"]:
            um = {r["seed"]: r[metric] for r in results[cond]["unmasked"]}
            ma = {r["seed"]: r[metric] for r in results[cond]["masked"]}
            common = sorted(set(um) & set(ma))
            d = np.array([ma[s] - um[s] for s in common])
            print(f"  {cond:8s} {metric:9s}: diff(m-u)={d.mean():+.4f} +/- {d.std():.4f}  (n={len(common)})")
    print("=" * 60)


if __name__ == "__main__":
    make_figure()