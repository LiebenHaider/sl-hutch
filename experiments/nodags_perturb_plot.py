"""
nodags_perturb_plot.py  --  3-panel figure for Perturb-seq clean-NODAGS results
===============================================================================

One row, three columns:
  (1) cocult held-out NLL trajectory over epochs, masked vs unmasked (mean+/-std)
  (2) final held-out NLL box plot across all three conditions, masked vs unmasked
  (3) MAE box plot across all three conditions, masked vs unmasked

Loads perturb_results.pt (dict from nodags_perturb.run) or takes the dict.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns


def _load(res):
    return torch.load(res, weights_only=False) if isinstance(res, str) else res


def _traj(results, cond, key):
    per = {}
    for r in results[cond][key]:
        for h in r["history"]:
            per.setdefault(h["epoch"], []).append(h["val_nll"])
    ep = sorted(per)
    return (np.array(ep),
            np.array([np.mean(per[e]) for e in ep]),
            np.array([np.std(per[e]) for e in ep]))


def make_figure(results, trajectory_condition="cocult", save=None):
    results = _load(results)
    conditions = list(results.keys())
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    pal = sns.color_palette("colorblind")
    c_un, c_ma = pal[3], pal[0]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    # ---- (1) NLL trajectory, one condition ----
    for key, color, lab in [("unmasked", c_un, "unmasked"), ("masked", c_ma, "masked")]:
        ep, m, s = _traj(results, trajectory_condition, key)
        ax[0].plot(ep, m, color=color, lw=2, label=lab)
        ax[0].fill_between(ep, m - s, m + s, color=color, alpha=0.2)
    ax[0].set_title(f"Held-out NLL trajectory ({trajectory_condition})",
                    loc="left", fontweight="bold")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("val NLL"); ax[0].legend(frameon=True)

    # ---- (2) final NLL box plot, all conditions ----
    _box(ax[1], results, conditions, "final_nll", c_un, c_ma)
    ax[1].set_title("Held-out NLL (final)", loc="left", fontweight="bold")
    ax[1].set_ylabel("val NLL")

    # ---- (3) MAE box plot, all conditions ----
    _box(ax[2], results, conditions, "mae", c_un, c_ma)
    ax[2].set_title("Interventional conditional-mean MAE", loc="left", fontweight="bold")
    ax[2].set_ylabel("MAE")

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300)
    plt.show(); plt.close()


def _box(ax, results, conditions, metric, c_un, c_ma):
    """Grouped box plot: for each condition, unmasked vs masked side by side."""
    positions, data, colors, ticks = [], [], [], []
    width = 0.35
    for i, cond in enumerate(conditions):
        u = [r[metric] for r in results[cond]["unmasked"]]
        m = [r[metric] for r in results[cond]["masked"]]
        positions += [i - width/2, i + width/2]
        data += [u, m]
        colors += [c_un, c_ma]
        ticks.append(i)
    bp = ax.boxplot(data, positions=positions, widths=width*0.9,
                    patch_artist=True, showmeans=True,
                    medianprops=dict(color="black"))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_xticks(ticks); ax.set_xticklabels(conditions)
    # legend proxies
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c_un, alpha=0.6, label="unmasked"),
                       Patch(facecolor=c_ma, alpha=0.6, label="masked")],
              frameon=True)


if __name__ == "__main__":
    make_figure("perturb_results.pt", trajectory_condition="cocult",
                save="fig_perturb.pdf")
