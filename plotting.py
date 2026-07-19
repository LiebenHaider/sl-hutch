"""
plotting.py
===========

Two plots, produces Figure 1.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns


def _style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    return sns.color_palette("colorblind")


def _save(name, save):
    if save:
        os.makedirs("./results", exist_ok=True)
        plt.savefig(f"./results/{name}.pdf", dpi=300)
    plt.show()
    plt.close()


def plot_standard(results_dict, save=True):
    r = results_dict
    palette = _style()

    # (a) k=1 noise vs theoretical zero
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=r["est_trace_k1"], color=palette[3], alpha=0.4,
                 label='Stochastic Est (k=1)', linewidth=1)
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5,
                label='Theoretical Trace(J) = 0')
    plt.title(r"$\mathbf{k=1}$ Term: Theoretical Zero vs. Estimator Noise",
              loc='left', fontweight='bold')
    plt.legend(frameon=True, loc='upper right', fontsize='small')
    plt.ylabel("LogDet Units")
    sns.despine(left=True, bottom=True)
    plt.xlabel("Training Epochs")
    plt.tight_layout()
    _save("standard_noise", save)

    # (b) expansion components k=2, k=3
    palette = _style()
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=r["log_exact"], color='black', linewidth=2.5,
                 label='Exact LogDet (GT)', zorder=5)
    k2_exact = [-0.5 * x for x in r["log_trace_k2_exact"]]
    sns.lineplot(data=k2_exact, color=palette[0], linewidth=2,
                 label=r'$-0.5 \cdot Tr(J^2)$ [Exact]')
    sns.lineplot(data=r["est_trace_k2"], color=palette[0], alpha=0.6,
                 linestyle=':', label='k=2 [Stochastic]')
    k3_exact = [(1/3) * x for x in r["log_trace_k3_exact"]]
    sns.lineplot(data=k3_exact, color=palette[2], linewidth=2,
                 label=r'$+\frac{1}{3} \cdot Tr(J^3)$ [Exact]')
    sns.lineplot(data=r["est_trace_k3"], color=palette[2], alpha=0.6,
                 linestyle=':', label='k=3 [Stochastic]')
    plt.title(r"Taylor Expansion Components ($k=2, k=3$)",
              loc='left', fontweight='bold')
    plt.legend(frameon=True, loc='upper right', fontsize='small')
    plt.ylabel("LogDet Units")
    sns.despine(left=True, bottom=True)
    plt.xlabel("Training Epochs")
    plt.tight_layout()
    _save("standard_exp_components", save)

    # (c) total accuracy: k>=2 vs incl. k=1
    palette = _style()
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=r["log_exact"], color='black', linewidth=2.5,
                 label='Exact LogDet', zorder=5)
    sns.lineplot(data=r["est_trace_total"], color=palette[1], linewidth=2,
                 label=r'Total Est ($k \geq 2$)')
    sns.lineplot(data=r["est_trace_total_w1"], color=palette[4], linewidth=1,
                 alpha=0.6, label='Total Est (Incl. $k=1$)')
    plt.title("Stochastic Approximation Accuracy", loc='left', fontweight='bold')
    plt.legend(frameon=True, loc='upper right', fontsize='small')
    plt.ylabel("LogDet Units")
    sns.despine(left=True, bottom=True)
    plt.xlabel("Training Epochs")
    plt.tight_layout()
    _save("standard_stoch_approx", save)

def plot_neumann(results_dict, save=True):
    r = results_dict
    palette = _style()

    plt.figure(figsize=(10, 4))
    sns.lineplot(data=r["neu_unmasked"], color=palette[3], alpha=0.5,
                 label='Neumann surrogate (unmasked, incl. $k{=}0$ seed)',
                 linewidth=1)
    sns.lineplot(data=r["neu_masked"], color=palette[0], alpha=0.9,
                 label='Neumann surrogate (masked, seed $\\to 0$)',
                 linewidth=1.5)
    plt.title(r"Neumann Surrogate: Structural-Zero Contribution in the $k{=}0$ Seed",
              loc='left', fontweight='bold')
    plt.legend(frameon=True, loc='upper right', fontsize='small')
    plt.ylabel("Surrogate Units")
    sns.despine(left=True, bottom=True)
    plt.xlabel("Training Epochs")
    plt.tight_layout()
    _save("neumann_surrogate", save)

    palette = _style()
    diff = [u - m for u, m in zip(r["neu_unmasked"], r["neu_masked"])]
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=diff, color=palette[3], alpha=0.6,
                 label=r'Unmasked $-$ Masked (seed contribution)', linewidth=1)
    plt.axhline(0, color='black', linestyle='--', linewidth=1.5,
                label='Expected contribution = Tr(J) = 0')
    plt.title(r"Seed Contribution to the Surrogate (Expected Zero)",
              loc='left', fontweight='bold')
    plt.legend(frameon=True, loc='upper right', fontsize='small')
    plt.ylabel("Surrogate Units")
    sns.despine(left=True, bottom=True)
    plt.xlabel("Training Epochs")
    plt.tight_layout()
    _save("neumann_seed_contribution", save)

def plot_complete(results_dict, save=True):
    r = results_dict
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    pal = sns.color_palette("colorblind");

    fig, ax = plt.subplots(2, 2, figsize=(20, 8))

    # Plot 1
    ax[0][0].plot(r["est_trace_k1"], color=pal[3], lw=2, 
               label='Stochastic Est (k=1)', alpha=0.8, linestyle=":")
    ax[0][0].axhline(0, color='black', linestyle='--', linewidth=2,
                label='Theoretical Trace(J) = 0')
    ax[0][0].set_title(r"a) $\mathbf{k=1}$ Term: Theoretical Zero vs. Estimator Noise",
              loc='left', fontweight='bold', fontsize=17)
    ax[0][0].set_xlabel("epoch", fontsize=14)
    ax[0][0].set_ylabel("log-det units", fontsize=14)
    ax[0][0].legend(frameon=True, fontsize=14)

    # Plot 2
    ax[0][1].plot(r["log_exact"], color='black', lw=2.5,
                 label='Exact LogDet (GT)')
    k2_exact = [-0.5 * x for x in r["log_trace_k2_exact"]]
    ax[0][1].plot(k2_exact, color=pal[0], linewidth=2,
                 label=r'$-0.5 \cdot Tr(J^2)$ [Exact]')
    ax[0][1].plot(r["est_trace_k2"], color=pal[0], alpha=0.8,
                 linestyle=':', label='k=2 [Stochastic]')
    k3_exact = [(1/3) * x for x in r["log_trace_k3_exact"]]
    ax[0][1].plot(k3_exact, color=pal[2], linewidth=2,
                 label=r'$+\frac{1}{3} \cdot Tr(J^3)$ [Exact]')
    ax[0][1].plot(r["est_trace_k3"], color=pal[2], alpha=0.8,
                 linestyle=':', label='k=3 [Stochastic]')
    ax[0][1].set_title(r"b) Taylor Expansion Components ($k=2, k=3$)",
              loc='left', fontweight='bold', fontsize=17)
    ax[0][1].set_ylabel("log-det units", fontsize=14)
    ax[0][1].set_xlabel("epoch", fontsize=14)
    ax[0][1].legend(frameon=True, loc='lower right', fontsize=14)

    # Plot 3
    ax[1][0].plot(r["log_exact"], color='black', linewidth=2,
                 label='Exact LogDet', zorder=5)
    ax[1][0].plot(r["est_trace_total"], color=pal[1], linewidth=2.5,
                 label=r'Total Est ($k \geq 2$)')
    ax[1][0].plot(r["est_trace_total_w1"], color=pal[4], linewidth=2,
                 alpha=0.8, label='Total Est (Incl. $k=1$)', linestyle=":")
    ax[1][0].set_title("c) Stochastic Approximation Accuracy", loc='left', fontweight='bold', fontsize=17)
    ax[1][0].legend(frameon=True, loc='lower right', fontsize=14)
    ax[1][0].set_ylabel("log-det units", fontsize=14)
    ax[1][0].set_xlabel("epoch", fontsize=14)

    # Plot 4
    ax[1][1].plot(r["neu_unmasked"], color=pal[7], alpha=0.8,
                 label='Neumann surrogate (unmasked, incl. $k{=}0$ seed)',
                 linewidth=2, linestyle=":")
    ax[1][1].plot(r["neu_masked"], color=pal[0], alpha=0.9,
                 label='Neumann surrogate (masked, seed $\\to 0$)',
                 linewidth=2.5)
    ax[1][1].set_title(r"d) Neumann Surrogate: Structural-Zero Contribution in the $k{=}0$ Seed",
              loc='left', fontweight='bold', fontsize=17)
    ax[1][1].legend(frameon=True, loc='lower right', fontsize=14)
    ax[1][1].set_ylabel("surrogate units", fontsize=14)
    ax[1][1].set_xlabel("epochs", fontsize=14)

    plt.tight_layout()
    if save:
        _save("complete_plot", save)
    plt.show(); plt.close()