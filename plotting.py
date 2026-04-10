import matplotlib.pyplot as plt
import seaborn as sns

def plot_logdet_validation(results_dict, save=True):
    log_trace_k1_exact = results_dict["log_trace_k1_exact"]
    est_trace_k1       = results_dict["est_trace_k1"]
    log_exact          = results_dict["log_exact"]
    log_trace_k2_exact = results_dict["log_trace_k2_exact"]
    est_trace_k2       = results_dict["est_trace_k2"]
    log_trace_k3_exact = results_dict["log_trace_k3_exact"]
    est_trace_k3       = results_dict["est_trace_k3"]
    est_trace_total    = results_dict["est_trace_total"]
    est_trace_total_w1 = results_dict["est_trace_total_w1"]

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    palette = sns.color_palette("colorblind")
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    ax = axes[0]
    sns.lineplot(data=est_trace_k1, ax=ax, color=palette[3], alpha=0.4, label='Stochastic Est (k=1)', linewidth=1)
    ax.axhline(0, color='black', linestyle='--', linewidth=1.5, label='Theoretical Trace(J) = 0')
    ax.set_title(r"$\mathbf{k=1}$ Term: Theoretical Zero vs. Estimator Noise", loc='left', fontweight='bold')
    
    ax = axes[1]
    sns.lineplot(data=log_exact, ax=ax, color='black', linewidth=2.5, label='Exact LogDet (GT)', zorder=5)
    k2_exact = [-0.5 * x for x in log_trace_k2_exact]
    sns.lineplot(data=k2_exact, ax=ax, color=palette[0], linewidth=2, label=r'$-0.5 \cdot Tr(J^2)$ [Exact]')
    sns.lineplot(data=est_trace_k2, ax=ax, color=palette[0], alpha=0.6, linestyle=':', label='k=2 [Stochastic]')
    k3_exact = [(1/3) * x for x in log_trace_k3_exact]
    sns.lineplot(data=k3_exact, ax=ax, color=palette[2], linewidth=2, label=r'$+\frac{1}{3} \cdot Tr(J^3)$ [Exact]')
    sns.lineplot(data=est_trace_k3, ax=ax, color=palette[2], alpha=0.6, linestyle=':', label='k=3 [Stochastic]')
    ax.set_title(r"Taylor Expansion Components ($k=2, k=3$)", loc='left', fontweight='bold')

    ax = axes[2]
    sns.lineplot(data=log_exact, ax=ax, color='black', linewidth=2.5, label='Exact LogDet', zorder=5)
    sns.lineplot(data=est_trace_total, ax=ax, color=palette[1], linewidth=2, label=r'Total Est ($k \geq 2$)')
    sns.lineplot(data=est_trace_total_w1, ax=ax, color=palette[4], linewidth=1, alpha=0.6, label='Total Est (Incl. $k=1$)')
    ax.set_title("Stochastic Approximation Accuracy", loc='left', fontweight='bold')

    for ax in axes:
        ax.legend(frameon=True, loc='upper right', fontsize='small')
        ax.set_ylabel("LogDet Units")
        sns.despine(ax=ax, left=True, bottom=True)

    axes[2].set_xlabel("Training Epochs")
    plt.tight_layout()
    if save:
        plt.savefig("validation.pdf", dpi=300)
    plt.show()