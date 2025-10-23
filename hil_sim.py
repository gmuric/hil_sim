
"""
hil_sim: Human-in-the-loop simulation utilities

"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
import copy
import random
from scipy.stats import gaussian_kde
import matplotlib as mpl
import matplotlib.patheffects as pe
from matplotlib.ticker import MaxNLocator, PercentFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from tqdm import tqdm

__all__ = [
    "SimConfig",
    "generate_probabilities",
    "f1_score",
    "simulate_once",
    "simulate_mc",
    "sweep_thresholds",
    "heatmap_ax",
    "heatmap_triptych",
    "_nature_rc",
    "_pareto_frontier",
    "plot_workload_vs_accuracy_pub",
    "plot_frontiers_multi_pub",
]

# ----------------------- Config -----------------------
@dataclass
class SimConfig:
    N: int = 2000               # number of candidate pairs
    mode: str = "beta_mixture"  # "beta_mixture" | "beta_right_skewed" | "beta_left_skewed" | "uniform" | "empirical"
    t_low: float = 0.50
    t_high: float = 0.95
    mc_trials: int = 100        # Monte Carlo trials (averaging)
    # Sweep grids
    t_low_grid: np.ndarray = np.round(np.linspace(0.01, 0.5, 40), 3)
    t_high_grid: np.ndarray = np.round(np.linspace(0.51, 0.99, 40), 3)
    rng_seed: int = 7
    # empirical data
    empirical_source: str = "../data/all_probabilities.csv"
    empirical_column: str = "Probability"
    empirical_sample: int = 2000


# ----------------------- Probability models -----------------------
def generate_probabilities(N, mode="beta_mixture", rng=None):
    rng = rng or np.random.default_rng()
    if mode == "uniform":
        return rng.uniform(0, 1, size=N)
    elif mode == "beta_mixture":
        mix = rng.uniform(0, 1, size=N) < 0.5
        p = np.empty(N)
        p[mix] = rng.beta(15, 2, size=mix.sum())   # peak near 1
        p[~mix] = rng.beta(2, 15, size=(~mix).sum())  # peak near 0
        return p
    elif mode == "beta_right_skewed":
        mix = rng.uniform(0, 1, size=N) < 0.7
        p = np.empty(N)
        p[mix] = rng.beta(15, 2, size=mix.sum())
        p[~mix] = rng.beta(2, 15, size=(~mix).sum())
        return p
    elif mode == "beta_left_skewed":
        mix = rng.uniform(0, 1, size=N) < 0.3
        p = np.empty(N)
        p[mix] = rng.beta(15, 2, size=mix.sum())
        p[~mix] = rng.beta(2, 15, size=(~mix).sum())
        return p
    else:
        raise ValueError(f"Unknown mode: {mode}")


# ----------------------- Metrics -----------------------
def f1_score(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


# ----------------------- Core simulation -----------------------
def simulate_once(p, t_low, t_high, rng=None):
    assert 0 <= t_low < t_high <= 1, "Require 0 <= t_low < t_high <= 1"
    rng = rng or np.random.default_rng()
    y = rng.binomial(1, p)  # calibrated labels

    ignore_mask = p < t_low
    review_mask = (p >= t_low) & (p < t_high)
    auto_mask = p >= t_high

    # Region counts split by actual class
    tp_auto = int(((y == 1) & auto_mask).sum())
    fp_auto = int(((y == 0) & auto_mask).sum())  # auto merges that are actually negatives
    tp_human = int(((y == 1) & review_mask).sum())  # humans only merge true positives
    review_neg = int(((y == 0) & review_mask).sum())  # reviewed negatives are NOT merged
    fn_ignore = int(((y == 1) & ignore_mask).sum())  # positives we ignored -> false negatives
    ignore_neg = int(((y == 0) & ignore_mask).sum())

    # Totals
    tp_total = tp_auto + tp_human
    tn_total = review_neg + ignore_neg
    P = int((y == 1).sum())
    N = int((y == 0).sum())

    # Predicted positives/negatives under this policy
    predicted_pos = int(auto_mask.sum()) + tp_human          # auto merges + human true merges
    predicted_neg = tn_total + fn_ignore                      # everyone else

    # -------- Positive class (label 1) --------
    tp_pos = tp_total
    fp_pos = fp_auto
    fn_pos = fn_ignore

    precision_pos = tp_pos / max(tp_pos + fp_pos, 1)
    recall_pos    = tp_pos / max(P, 1)
    f1_pos        = f1_score(precision_pos, recall_pos)

    # -------- Negative class (label 0 treated as the "positive" for metrics) --------
    # Relabeling yields: TP_neg = TN, FP_neg = FN_pos, FN_neg = FP_pos
    tp_neg = tn_total
    fp_neg = fn_pos
    fn_neg = fp_pos

    precision_neg = tp_neg / max(tp_neg + fp_neg, 1)
    recall_neg    = tp_neg / max(N, 1)
    f1_neg        = f1_score(precision_neg, recall_neg)

    # -------- Macro averages --------
    macro_precision = 0.5 * (precision_pos + precision_neg)
    macro_recall    = 0.5 * (recall_pos    + recall_neg)
    macro_f1        = 0.5 * (f1_pos        + f1_neg)

    # For backward compatibility with "overall" = positive-class metrics
    precision_overall = precision_pos
    recall_overall    = recall_pos
    precision_auto    = tp_auto / max(int(auto_mask.sum()), 1) if auto_mask.any() else float("nan")
    f1_overall        = f1_score(precision_overall, recall_overall)

    return {
        "t_low": t_low, "t_high": t_high,
        "reviewed": int(review_mask.sum()),
        "auto_merges": int(auto_mask.sum()),
        "ignored": int(ignore_mask.sum()),
        "tp_auto": tp_auto, "fp_auto": fp_auto,
        "tp_human": tp_human, "fn_ignore": fn_ignore,
        "tp_total": tp_total, "tn_total": tn_total,
        "predicted_positive_total": predicted_pos,
        "predicted_negative_total": predicted_neg,
        # original "overall" = positive-class metrics
        "precision_overall": precision_overall,
        "recall_overall": recall_overall,
        "precision_auto": precision_auto,
        "f1_overall": f1_overall,
        # explicit per-class metrics
        "precision_pos": precision_pos, "recall_pos": recall_pos, "f1_pos": f1_pos,
        "precision_neg": precision_neg, "recall_neg": recall_neg, "f1_neg": f1_neg,
        # macro averages
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        # confusion-matrix-style counts
        "fp_pos": fp_pos, "fn_pos": fn_pos,
        "tp_neg": tp_neg, "fp_neg": fp_neg, "fn_neg": fn_neg,
        "P": P, "N": N
    }


def simulate_mc(N, t_low, t_high, mode="beta_mixture", mc_trials=50, rng_seed=7,
                l=None, empirical_sample=50000):
    rng = np.random.default_rng(rng_seed)
    rows = []
    if mode == "empirical":
        l = list(l) if l is not None else []
        for _ in range(mc_trials):
            p = random.sample(l, empirical_sample)
            rows.append(simulate_once(p, t_low, t_high, rng=rng))
    else:
        for _ in range(mc_trials):
            p = generate_probabilities(N, mode=mode, rng=rng)
            rows.append(simulate_once(p, t_low, t_high, rng=rng))
    df = pd.DataFrame(rows)
    out = df.mean(numeric_only=True).to_dict()
    out["mc_trials"] = mc_trials
    out["N"] = N
    out["mode"] = mode
    return out


def sweep_thresholds(cfg: SimConfig):
    TL, TH = cfg.t_low_grid, cfg.t_high_grid
    Z_total = np.full((len(TL), len(TH)), np.nan)
    Z_review = np.full_like(Z_total, np.nan)
    Z_fp = np.full_like(Z_total, np.nan)
    Z_fn = np.full_like(Z_total, np.nan)
    Z_f1 = np.full_like(Z_total, np.nan)
    Z_pr = np.full_like(Z_total, np.nan)
    Z_rc = np.full_like(Z_total, np.nan)
    Z_am = np.full_like(Z_total, np.nan)
    Z_ig = np.full_like(Z_total, np.nan)
    Z_mf1 = np.full_like(Z_total, np.nan)
    Z_mpr = np.full_like(Z_total, np.nan)
    Z_mrc = np.full_like(Z_total, np.nan)

    if cfg.mode == 'empirical':
        l = list(pd.read_csv(cfg.empirical_source)[cfg.empirical_column])
    else:
        l = []

    rows = []
    rng_seed = cfg.rng_seed
    for i, tl in enumerate(tqdm(TL, desc="Sweeping thresholds", ncols=100)):
        for j, th in enumerate(TH):
            if tl >= th:
                continue
            rng_seed += 17  # drift seed for variety
            res = simulate_mc(cfg.N, tl, th, cfg.mode, cfg.mc_trials, rng_seed, l, cfg.empirical_sample)
            Z_total[i, j] = res["tp_total"]
            Z_review[i, j] = res["reviewed"]
            Z_fp[i, j] = res["fp_auto"]
            Z_fn[i, j] = res["fn_ignore"]
            Z_f1[i, j] = res["f1_overall"]
            Z_pr[i, j] = res["precision_overall"]
            Z_rc[i, j] = res["recall_overall"]
            Z_am[i, j] = res["auto_merges"]
            Z_ig[i, j] = res["ignored"]
            Z_mf1[i, j] = res["macro_f1"]
            Z_mpr[i, j] = res["macro_precision"]
            Z_mrc[i, j] = res["macro_recall"]
            rows.append({"t_low": tl, "t_high": th,
                         "total_correct": Z_total[i, j],
                         "reviewed": Z_review[i, j],
                         "auto_merges": Z_am[i, j],
                         "ignored": Z_ig[i, j],
                         "false_positives_auto": Z_fp[i, j],
                         "false_negatives_ignore": Z_fn[i, j],
                         "f1_overall": Z_f1[i, j],
                         "precision_overall": Z_pr[i, j],
                         "recall_overall": Z_rc[i, j],
                         "macro_f1": Z_mf1[i, j],
                         "macro_precision": Z_mpr[i, j],
                         "macro_recall": Z_mrc[i, j]
                        })
    sweep_df = pd.DataFrame(rows)
    results = {
        "TL": TL,
        "TH": TH,
        "Z_total": Z_total,
        "Z_review": Z_review,
        "Z_fp": Z_fp,
        "Z_fn": Z_fn,
        "Z_f1": Z_f1,
        "Z_pr": Z_pr,
        "Z_rc": Z_rc,
        "Z_am": Z_am,
        "Z_ig": Z_ig,
        "Z_mf1": Z_mf1,
        "Z_mpr": Z_mpr,
        "Z_mrc": Z_mrc,
        "sweep_df": sweep_df
    }
    return results


# ----------------------- Plotting -----------------------
def heatmap_ax(
    ax, Z, x_grid, y_grid, title, zlabel,
    as_percent=False, N=None,
    cmap="magma", vmin=None, vmax=None,
    mask_invalid_upper_triangle=True,
    show_ylabel=True,
):

    # centers -> edges for pcolormesh
    def _to_edges(grid):
        g = np.asarray(grid)
        step = np.diff(g)
        left  = g[0]  - step[0]/2
        right = g[-1] + step[-1]/2
        return np.concatenate([[left], g[:-1] + step/2, [right]])

    Xe = _to_edges(x_grid)
    Ye = _to_edges(y_grid)

    Zplot = np.array(Z, copy=True)
    if mask_invalid_upper_triangle:
        TL, TH = np.meshgrid(y_grid, x_grid, indexing="ij")
        invalid = TL > TH
        Zplot = np.ma.array(Zplot, mask=invalid)

    # Heatmap
    im = ax.pcolormesh(Xe, Ye, Zplot, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    # Diagonal guide
    ax.plot([x_grid.min(), x_grid.max()], [y_grid.min(), y_grid.max()],
            linestyle="--", linewidth=0.8, alpha=0.6)

    # Labels & title
    ax.set_xlabel(r"Upper threshold $\tau_{\mathrm{u}}$")
    if show_ylabel:
        ax.set_ylabel(r"Lower threshold $\tau_{\mathrm{l}}$")
    else:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    ax.set_title(title, pad=6)

    # Ticks
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(length=3, width=0.8)

    # Clean frame
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Slim, inset colorbar that never overlaps neighbors
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4.5%", pad=0.10)
    cbar = ax.figure.colorbar(im, cax=cax)
    if as_percent:
        if N is not None:
            cbar.formatter = PercentFormatter(xmax=N, decimals=1)
        else:
            cbar.formatter = PercentFormatter(xmax=1.0, decimals=1)
        cbar.update_ticks()
    cbar.ax.tick_params(length=3, width=0.8, labelrotation=0)  # keep labels horizontal
    cbar.set_label(zlabel)

    return im, cbar


def heatmap_triptych(
    triples,
    as_percent=False,
    Ns=(None, None, None),
    cmaps=("magma", "viridis", "cividis"),
    vmins=(None, None, None),
    vmaxes=(None, None, None),
    dpi=300,
    figsize=(13.5, 3.8),
    wspace=0.35,
    savepath=None,
    suptitle=None,
    suptitle_fontsize=16,
    suptitle_y=1.03
):
    plt.rcParams.update({
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })

    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=False)
    fig.subplots_adjust(wspace=wspace)

    for i, (ax, triple) in enumerate(zip(axes, triples)):
        Z, xg, yg, title, zlabel = triple
        heatmap_ax(
            ax, Z, xg, yg, title, zlabel,
            as_percent=as_percent, N=Ns[i],
            cmap=cmaps[i], vmin=vmins[i], vmax=vmaxes[i],
            mask_invalid_upper_triangle=True,
            show_ylabel=(i == 0),
        )

    if suptitle:
        fig.suptitle(suptitle, fontsize=suptitle_fontsize, y=suptitle_y, weight="semibold")
        # leave room for the title
        fig.subplots_adjust(top=0.88)

    if savepath:
        fig.savefig(savepath, bbox_inches="tight")
    return fig, axes


def _nature_rc():
    mpl.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "xtick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.major.size": 3.5,
        "ytick.minor.size": 2.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    })


def _pareto_frontier(df, x_col, y_col, minimize_x=True, maximize_y=True):
    d = df[[x_col, y_col, "t_low", "t_high"]].dropna().copy()
    d["_x"] = -d[x_col] if not minimize_x else d[x_col]
    d["_y"] = -d[y_col] if not maximize_y else d[y_col]
    d = d.sort_values("_x", kind="mergesort")
    keep_mask, best_y = [], -np.inf
    for val in d["_y"]:
        if val >= best_y:
            keep_mask.append(True); best_y = val
        else:
            keep_mask.append(False)
    frontier = d[keep_mask].copy().sort_values(x_col, kind="mergesort")
    return frontier[[x_col, y_col, "t_low", "t_high"]]


def plot_workload_vs_accuracy_pub(
    sweep_df,
    metric="f1_overall",
    y_label="",
    N=None,
    annotate_n=10,
    panel_label=None,
    save_path=None,
    ax=None
):
    assert N is not None and N > 0, "Provide N (total items) to show workload in percent."
    _nature_rc()

    d = sweep_df[["t_low","t_high","reviewed",metric]].dropna().copy()
    d["workload_pct"] = 100.0 * d["reviewed"] / float(N)

    frontier = _pareto_frontier(d, x_col="reviewed", y_col=metric,
                                minimize_x=True, maximize_y=True).copy()
    frontier["workload_pct"] = 100.0 * frontier["reviewed"] / float(N)

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(3.35, 2.6))
        created_fig = True
    else:
        fig = ax.figure

    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="0.88", linewidth=0.6, alpha=0.9)

    ax.scatter(
        d["workload_pct"], d[metric],
        s=10, c="0.35", alpha=0.55, linewidths=0, rasterized=True, zorder=1
    )

    ax.plot(frontier["workload_pct"], frontier[metric], lw=1.6, color="0.0", zorder=2)
    ax.plot(frontier["workload_pct"], frontier[metric],
            marker="o", ms=4.0, mec="0.0", mfc="1.0", lw=0, zorder=3)

    if annotate_n and len(frontier) > 0:
        idxs = np.linspace(0, len(frontier) - 1, num=min(annotate_n, len(frontier)), dtype=int)
        for k in idxs[0:-1]:
            row = frontier.iloc[k]
            ax.annotate(
                rf"$\tau_{{l}}={row['t_low']:.2f},\ \tau_{{u}}={row['t_high']:.2f}$",
                xy=(row["workload_pct"], row[metric]),
                xytext=(10, 8),
                textcoords="offset points",
                fontsize=7, color="0.1", va="bottom", ha="left",
                zorder=4,
                path_effects=[pe.withStroke(linewidth=3, foreground="white", alpha=0.9)]
            )

    ax.set_xlabel("Human review load (% of items)")
    ax.set_ylabel(y_label)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlim(-2, min(100, max(50, d["workload_pct"].max() * 1.05)))

    y_min, y_max = d[metric].min(), d[metric].max()
    pad = (y_max - y_min) * 0.06 if y_max > y_min else 0.02
    ax.set_ylim(y_min - pad, y_max + pad)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    if panel_label:
        ax.text(-0.12, 1.02, panel_label, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(pad=0.5)
    if save_path:
        fig.savefig(save_path)
    if created_fig:
        plt.show()
    return frontier


_NATURE_COLORS = [
    "#4C78A8",  # blue
    "#F58518",  # orange
    "#E45756",  # red
    "#72B7B2",  # teal
    "#54A24B",  # green
    "#B279A2",  # purple
]


def plot_frontiers_multi_pub(
    simulations,
    metric="f1_overall",
    y_label="",
    annotate_n=6,
    panel_label=None,
    save_path=None,
    ax=None
):
    """
    Plot multiple Pareto frontiers (no scatter cloud, Nature-style colors).
    simulations: list of dicts with keys {"df", "N", "label"} (+ optional style keys).
    """
    _nature_rc()

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(3.35, 2.6))
        created_fig = True
    else:
        fig = ax.figure

    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="0.88", linewidth=0.6, alpha=0.9)

    marker_cycle = ["o", "s", "D", "^", "v", "P", "X", "<", ">"]
    frontiers_dict = {}
    all_workloads, all_ys = [], []

    for i, sim in enumerate(simulations):
        df = sim["df"].copy()
        N = float(sim["N"])
        label = sim.get("label", f"Series {i+1}")

        d = df[["t_low", "t_high", "reviewed", metric]].dropna().copy()
        d["workload_pct"] = 100.0 * d["reviewed"] / N

        frontier = _pareto_frontier(d, x_col="reviewed", y_col=metric,
                                    minimize_x=True, maximize_y=True).copy()
        frontier["workload_pct"] = 100.0 * frontier["reviewed"] / N

        all_workloads.append(frontier["workload_pct"].values)
        all_ys.append(frontier[metric].values)

        color = sim.get("color", _NATURE_COLORS[i % len(_NATURE_COLORS)])
        linestyle = sim.get("linestyle", "-")
        marker = sim.get("marker", marker_cycle[i % len(marker_cycle)])

        ax.plot(frontier["workload_pct"], frontier[metric],
                lw=1.6, color=color, linestyle=linestyle, label=label, zorder=2)
        ax.plot(frontier["workload_pct"], frontier[metric],
                marker=marker, ms=2.8, mec=color, mfc="white", lw=0, zorder=3)

        if annotate_n and len(frontier) > 0:
            idxs = np.linspace(0, len(frontier) - 1,
                               num=min(annotate_n, len(frontier)),
                               dtype=int)
            for k in idxs[:-1]:
                row = frontier.iloc[k]
                ax.annotate(
                    f"tl={row['t_low']:.2f}, th={row['t_high']:.2f}",
                    xy=(row["workload_pct"], row[metric]),
                    xytext=(10, 8),
                    textcoords="offset points",
                    fontsize=7, color="0.1", va="bottom", ha="left",
                    zorder=4,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white", alpha=0.9)]
                )

        frontiers_dict[label] = frontier[["workload_pct", metric, "t_low", "t_high", "reviewed"]].copy()

    ax.set_xlabel("Human review load (% of items)")
    ax.set_ylabel(y_label)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    if all_workloads:
        x_max = max(np.max(w) for w in all_workloads if len(w) > 0)
        ax.set_xlim(-2, min(100, max(50, x_max * 1.05)))
    if all_ys:
        y_min = min(np.min(y) for y in all_ys if len(y) > 0)
        y_max = max(np.max(y) for y in all_ys if len(y) > 0)
        pad = (y_max - y_min) * 0.06 if y_max > y_min else 0.02
        ax.set_ylim(y_min - pad, y_max + pad)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    leg = ax.legend(frameon=False, handlelength=2.5, handletextpad=0.6, borderaxespad=0.4)
    if leg:
        for lh in leg.legendHandles:
            try:
                lh.set_markeredgewidth(0.8)
            except Exception:
                pass

    if panel_label:
        ax.text(-0.12, 1.02, panel_label, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left")

    fig.tight_layout(pad=0.5)
    if save_path:
        fig.savefig(save_path)
    if created_fig:
        plt.show()

    return frontiers_dict
