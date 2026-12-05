import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


def _finalize_fig(fig, save_path=None, show=True):
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_causality_result(result, title=None, figsize=(11.2, 4.3), save_path=None, show=True):
    """Plot permutation null distribution, observed statistic, effect sizes, and MSE reduction."""
    null_dist = np.asarray(result.get("null_distribution", []), dtype=np.float64)
    obs = result["observed_statistic"]
    pval = result["p_value"]
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    if len(null_dist) > 0:
        axes[0].hist(null_dist, bins=min(20, max(8, len(null_dist) // 4)), color="#a6bddb", edgecolor="#2b8cbe", alpha=0.85, density=True, label="Null Permutations")
        axes[0].axvline(np.mean(null_dist), color="#4d4d4d", linestyle=":", lw=1.4, label=f"Null Mean ({np.mean(null_dist):.3f})")
    axes[0].axvline(obs, color="#d95f02" if result["is_causal"] else "#636363", linestyle="--", lw=2.2, label=f"Observed S_obs ({obs:.4f})")
    axes[0].set_xlabel("Relative MSE Gain (S_obs)")
    axes[0].set_ylabel("Density")
    axes[0].set_title(title or f"Permutation Null ({result['model_type']} | {result['conditional_null']})")
    info_txt = (
        f"p = {pval:.4f} ({'Causal' if result['is_causal'] else 'Non-causal'})\n"
        f"R2_partial = {result.get('partial_r2', 0.0):.4f}\n"
        f"Cohen f2 = {result.get('cohens_f2', 0.0):.4f}\n"
        f"TE = {result.get('transfer_entropy_nats', 0.0):.4f} nats\n"
        f"z = {result.get('z_score', 0.0):.2f}"
    )
    axes[0].text(0.03, 0.96, info_txt, transform=axes[0].transAxes, va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9))
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.25)

    mses = [result["mse_restricted"], result["mse_full"]]
    bars = axes[1].bar(["Restricted (H0)", "Full (H1)"], mses, color=["#969696", "#1b9e77" if result["is_causal"] else "#7570b3"], width=0.52)
    for b, v in zip(bars, mses):
        axes[1].text(b.get_x() + b.get_width() / 2.0, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("Out-of-Sample MSE")
    sub_ttl = "Forecast Error Comparison"
    if "entity_improved_ratio" in result:
        sub_ttl += f" (Entities Improved: {100.0 * result['entity_improved_ratio']:.0f}%)"
    axes[1].set_title(sub_ttl)
    axes[1].grid(axis="y", alpha=0.25)
    return _finalize_fig(fig, save_path=save_path, show=show)


def plot_causality_network(
    net_df, metric="observed_statistic", fdr=True, alpha=0.05, title=None, figsize=(13.2, 5.2), save_path=None, show=True
):
    """Plot annotated causal heatmap and pure-matplotlib directed graph."""
    p_col = "p_value_fdr" if (fdr and "p_value_fdr" in net_df.columns) else "p_value"
    piv_m = net_df.pivot(index="source", columns="target", values=metric).fillna(0.0)
    piv_p = net_df.pivot(index="source", columns="target", values=p_col).fillna(1.0)
    nodes = list(piv_m.index)
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    im = axes[0].imshow(piv_m.values, cmap="YlGnBu")
    axes[0].set_xticks(range(len(piv_m.columns)))
    axes[0].set_yticks(range(len(nodes)))
    axes[0].set_xticklabels(piv_m.columns, rotation=30, ha="right")
    axes[0].set_yticklabels(nodes)
    axes[0].set_title(title or f"Causal Matrix ({metric}; stars = {p_col})")
    for i in range(len(nodes)):
        for j in range(len(piv_m.columns)):
            pv = piv_p.values[i, j]
            st = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
            axes[0].text(j, i, f"{piv_m.values[i, j]:.3f}{st}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=axes[0], shrink=0.82)

    n_nodes = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    pos = {nd: (np.cos(a), np.sin(a)) for nd, a in zip(nodes, angles)}
    ax_g = axes[1]
    for nd, (x0, y0) in pos.items():
        ax_g.scatter([x0], [y0], s=1400, color="#deebf7", edgecolors="#08519c", linewidths=1.8, zorder=3)
        ax_g.text(x0, y0, nd, ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=4)

    sig_edges = net_df[(net_df[p_col] < alpha) & (net_df[metric] > 0)]
    max_val = max(float(sig_edges[metric].max()), 1e-6) if len(sig_edges) > 0 else 1.0
    for _, row in sig_edges.iterrows():
        x1, y1 = pos[row["source"]]
        x2, y2 = pos[row["target"]]
        lw = 1.2 + 2.8 * (float(row[metric]) / max_val)
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2), connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>,head_length=8,head_width=5", shrinkA=22, shrinkB=22,
            linewidth=lw, color="#084594", alpha=0.88, zorder=2,
        )
        ax_g.add_patch(arr)
    ax_g.set_xlim(-1.38, 1.38)
    ax_g.set_ylim(-1.38, 1.38)
    ax_g.set_title(f"Directed Causal Graph ({p_col} < {alpha})")
    ax_g.axis("off")
    return _finalize_fig(fig, save_path=save_path, show=show)


def plot_bidirectional_comparison(bi_res, title=None, figsize=(9.6, 4.2), save_path=None, show=True):
    """Compare X -> Y and Y -> X across S_obs, Transfer Entropy, and -log10(p)."""
    r1, r2 = bi_res["x_to_y"], bi_res["y_to_x"]
    labels = ["X -> Y", "Y -> X"]
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    axes[0].bar(labels, [r1["observed_statistic"], r2["observed_statistic"]], color=["#1b9e77" if r1["is_causal"] else "#969696", "#1b9e77" if r2["is_causal"] else "#969696"], width=0.5)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_title("Relative Gain (S_obs)")

    axes[1].bar(labels, [r1.get("transfer_entropy_bits", 0.0), r2.get("transfer_entropy_bits", 0.0)], color=["#386cb0", "#386cb0"], width=0.5)
    axes[1].set_title("Transfer Entropy (bits)")

    nlp = [-np.log10(max(r1["p_value"], 1e-6)), -np.log10(max(r2["p_value"], 1e-6))]
    axes[2].bar(labels, nlp, color=["#d95f02" if r1["is_causal"] else "#969696", "#d95f02" if r2["is_causal"] else "#969696"], width=0.5)
    axes[2].axhline(-np.log10(0.05), color="black", linestyle="--", lw=1.1, label="p = 0.05")
    axes[2].set_title("-log10(p-value)")
    axes[2].legend(fontsize=8)

    fig.suptitle(title or f"Bidirectional Causality: {bi_res['relationship']}", fontsize=11, y=1.02)
    return _finalize_fig(fig, save_path=save_path, show=show)


def plot_panel_comparison(results, group_col="model_type", value_col="observed_statistic", title=None, figsize=(10.5, 4.4), save_path=None, show=True):
    """Plot panel causal effect sizes and entity-improvement ratios across models or hypotheses."""
    df = pd.DataFrame(results) if not isinstance(results, pd.DataFrame) else results.copy()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    colors = ["#1b9e77" if bool(c) else "#969696" for c in df["is_causal"]]
    x_lbl = df[group_col].astype(str)

    axes[0].bar(x_lbl, df[value_col], color=colors, width=0.55)
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_ylabel(value_col)
    axes[0].set_title("Effect Size (Green = Significant)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.25)

    if "entity_improved_ratio" in df.columns:
        axes[1].bar(x_lbl, 100.0 * df["entity_improved_ratio"], color="#386cb0", width=0.55)
        axes[1].axhline(50.0, color="black", linestyle="--", lw=1.0)
        axes[1].set_ylim(0, 105)
        axes[1].set_ylabel("Entities Improved (%)")
        axes[1].set_title("Cross-Sectional Consistency")
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].grid(axis="y", alpha=0.25)
    else:
        axes[1].axis("off")

    if title:
        fig.suptitle(title, fontsize=11, y=1.02)
    return _finalize_fig(fig, save_path=save_path, show=show)
