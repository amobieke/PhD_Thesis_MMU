"""
Figure generation for BWA-FL paper.

Run AFTER main.py (and optionally ablation_study.py, scalability_study.py):

    python figures.py

Outputs (PDF + PNG) are written to CFG.FIGURES_DIR  (default: ./figures/).

Figures produced
----------------
  figure1_survival.{pdf,png}       — Figure 1: Node survival curve
  figure2_ablation_theta.{pdf,png} — Figure 2: Ablation on θ
  figure3_scalability.{pdf,png}    — Figure 3: Lifetime gain vs N
  figure4_convergence.{pdf,png}    — Bonus: Test accuracy per round
"""

import json
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt
import numpy as np

from config import CFG

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.labelsize":    12,
    "axes.titlesize":    12,
    "legend.fontsize":   10,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

COLORS = {
    "bwa_fl":      "#1f77b4",
    "fedavg":      "#d62728",
    "fedprox":     "#ff7f0e",
    "fedavg_topk": "#9467bd",
    "susfl":       "#2ca02c",
}
LABELS = {
    "bwa_fl":      "BWA-FL (Ours)",
    "fedavg":      "FedAvg",
    "fedprox":     "FedProx",
    "fedavg_topk": "FedAvg + Top-K (rho=0.5)",
    "susfl":       "SusFL",
}
LINESTYLES = {
    "bwa_fl":      "-",
    "fedavg":      "--",
    "fedprox":     "-.",
    "susfl":       ":",
    "fedavg_topk": (0, (3, 1, 1, 1)),
}


# ── I/O helpers ───────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, stem: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path)
        print(f"  Saved: {path}")
    plt.close(fig)


def _load_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        print(f"  [skip] file not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


# ── Figure 1 — Node Survival Curve ───────────────────────────────────────────

def plot_figure1(summary: dict, out_dir: str) -> None:
    """Active nodes per round for all methods (mean ± 1 std band)."""
    rounds = np.arange(1, CFG.NUM_ROUNDS + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    for method, stats in summary.items():
        mean = np.array(stats["alive_history_mean"])
        std  = np.array(stats.get("alive_history_std", np.zeros_like(mean)))
        x = rounds[: len(mean)]

        ax.plot(
            x, mean,
            color=COLORS.get(method, "#888"),
            linestyle=LINESTYLES.get(method, "-"),
            linewidth=2.0,
            label=LABELS.get(method, method),
        )
        ax.fill_between(x, mean - std, mean + std,
                        color=COLORS.get(method, "#888"), alpha=0.12)

    # 50 % threshold line
    half = CFG.NUM_CLIENTS // 2
    ax.axhline(half, color="black", linestyle=":", linewidth=1.2, alpha=0.55)
    ax.text(2, half + 0.9, "50 % survival threshold",
            fontsize=8.5, color="black", alpha=0.65)

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Active Nodes")
    ax.set_xlim(1, CFG.NUM_ROUNDS)
    ax.set_ylim(0, CFG.NUM_CLIENTS + 3)
    ax.legend(loc="lower left", framealpha=0.9)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_title(f"Figure 1 — Node Survival Curve (N={CFG.NUM_CLIENTS}, HAR)")
    fig.tight_layout()
    _save(fig, "figure1_survival", out_dir)


# ── Figure 2 — Ablation: Compression Threshold θ ─────────────────────────────

def plot_figure2(ablation: dict, out_dir: str) -> None:
    """
    Heatmap figure: accuracy and network lifetime for 2x2 grid of
    (theta_low x theta_high) ablation pairs.

    ablation: {"tL_tH": {"theta_low": float, "theta_high": float,
                          "accuracy": float, "lifetime": float, ...}}
    """
    # Collect valid (theta_low, theta_high) pairs
    entries = [(v["theta_low"], v["theta_high"], v["accuracy"], v["lifetime"])
               for v in ablation.values()
               if "theta_low" in v and "theta_high" in v]
    if not entries:
        print("  plot_figure2: no valid 2x2 ablation entries found.")
        return

    thetas_low  = sorted(set(e[0] for e in entries))
    thetas_high = sorted(set(e[1] for e in entries))
    acc_grid  = np.full((len(thetas_low), len(thetas_high)), np.nan)
    life_grid = np.full((len(thetas_low), len(thetas_high)), np.nan)

    for tl, th, acc, life in entries:
        if tl in thetas_low and th in thetas_high:
            i = thetas_low.index(tl)
            j = thetas_high.index(th)
            acc_grid[i, j]  = acc * 100
            life_grid[i, j] = life

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, grid, title, cmap in [
        (ax1, acc_grid,  "(a) Test Accuracy (%)",            "Blues"),
        (ax2, life_grid, "(b) Network Lifetime (rounds)",    "Reds"),
    ]:
        im = ax.imshow(grid, cmap=cmap, aspect="auto",
                       origin="lower", vmin=np.nanmin(grid), vmax=np.nanmax(grid))
        ax.set_xticks(range(len(thetas_high)))
        ax.set_xticklabels([f"{h}" for h in thetas_high])
        ax.set_yticks(range(len(thetas_low)))
        ax.set_yticklabels([f"{l}" for l in thetas_low])
        ax.set_xlabel("theta_high (Low/Healthy boundary)")
        ax.set_ylabel("theta_low (Critical/Low boundary)")
        ax.set_title(title)
        # Annotate cells
        for i in range(len(thetas_low)):
            for j in range(len(thetas_high)):
                val = grid[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=9, color="black")
        # Highlight default (0.3, 0.6)
        if 0.3 in thetas_low and 0.6 in thetas_high:
            bi, bj = thetas_low.index(0.3), thetas_high.index(0.6)
            ax.add_patch(plt.Rectangle(
                (bj - 0.5, bi - 0.5), 1, 1,
                fill=False, edgecolor="red", linewidth=2.5, zorder=5
            ))
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Figure 2 — Ablation: Compression Thresholds theta_low x theta_high"
        f" (N={CFG.NUM_CLIENTS}, HAR, {CFG.NUM_SEEDS} seeds)",
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, "figure2_ablation_theta", out_dir)


# ── Figure 3 — Scalability ────────────────────────────────────────────────────

def _scal_get(scalability: dict, n: int, key: str) -> float:
    """Extract mean lifetime from scalability dict (handles old and new format)."""
    entry = scalability[str(n)][key]
    if isinstance(entry, dict):
        return entry["mean"]   # new format: {"mean": x, "std": y}
    return float(entry)        # old format: raw float


def _scal_std(scalability: dict, n: int, key: str) -> float:
    entry = scalability[str(n)].get(key)
    if isinstance(entry, dict):
        return entry.get("std", 0.0)
    return scalability[str(n)].get(f"{key}_std", 0.0)


def plot_figure3(scalability: dict, out_dir: str) -> None:
    """
    Grouped bar chart: absolute network lifetime for all strategies vs N.

    Handles both old format {N: {bwa_fl: float, fedavg: float}}
    and new format {N: {bwa_fl: {mean, std}, ...}}.
    """
    Ns = sorted(int(k) for k in scalability)
    strategies = ["bwa_fl", "fedavg", "fedprox", "fedavg_topk", "susfl"]
    # Filter to strategies present in data
    present = [s for s in strategies if s in scalability[str(Ns[0])]]

    n_groups = len(Ns)
    n_bars   = len(present)
    width    = 0.15
    x_pos    = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for i, key in enumerate(present):
        means = [_scal_get(scalability, n, key) for n in Ns]
        stds  = [_scal_std(scalability, n, key)  for n in Ns]
        offset = (i - n_bars / 2 + 0.5) * width
        bars = ax.bar(
            x_pos + offset, means,
            width=width * 0.92,
            color=COLORS.get(key, "#888"),
            label=LABELS.get(key, key),
            yerr=stds,
            capsize=3,
            error_kw={"elinewidth": 1.2, "capthick": 1.2},
        )

    # Annotate BWA-FL gain over FedAvg above each group
    for gi, n in enumerate(Ns):
        bwa_mean   = _scal_get(scalability, n, "bwa_fl")
        fedavg_mean = _scal_get(scalability, n, "fedavg")
        gain = (bwa_mean / max(fedavg_mean, 1) - 1.0) * 100
        ax.text(
            x_pos[gi], bwa_mean + 2,
            f"+{gain:.0f}%\nvs FedAvg",
            ha="center", va="bottom", fontsize=8.5,
            color=COLORS["bwa_fl"], fontweight="bold",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"N = {n}" for n in Ns])
    ax.set_xlabel("Number of IoT Nodes (N)")
    ax.set_ylabel("Network Lifetime (rounds, 50% survival threshold)")
    ax.set_title("Figure 3 — Scalability: Network Lifetime vs N (HAR, 3 seeds)")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    _save(fig, "figure3_scalability", out_dir)


# ── Figure 4 — Accuracy Convergence (bonus) ───────────────────────────────────

def plot_figure4(summary: dict, out_dir: str) -> None:
    """Test accuracy per round for all methods."""
    rounds = np.arange(1, CFG.NUM_ROUNDS + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))

    for method, stats in summary.items():
        mean = np.array(stats["accuracy_history_mean"]) * 100
        std  = np.array(stats.get("accuracy_history_std", np.zeros_like(mean))) * 100
        x = rounds[: len(mean)]

        ax.plot(
            x, mean,
            color=COLORS.get(method, "#888"),
            linestyle=LINESTYLES.get(method, "-"),
            linewidth=2.0,
            label=LABELS.get(method, method),
        )
        ax.fill_between(x, mean - std, mean + std,
                        color=COLORS.get(method, "#888"), alpha=0.12)

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xlim(1, CFG.NUM_ROUNDS)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_title(f"Figure 4 — Test Accuracy Convergence (N={CFG.NUM_CLIENTS}, HAR)")
    fig.tight_layout()
    _save(fig, "figure4_convergence", out_dir)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    out_dir = CFG.FIGURES_DIR

    # Figure 1 & 4 — prefer summary_har.json, fall back to summary.json
    for fname in ("summary_har.json", "summary.json"):
        summary_path = os.path.join(CFG.RESULTS_DIR, fname)
        summary = _load_json(summary_path)
        if summary:
            break
    if summary:
        print("\n[Figure 1] Node survival curve")
        plot_figure1(summary, out_dir)
        print("\n[Figure 4] Accuracy convergence")
        plot_figure4(summary, out_dir)
    else:
        print("Run main.py first to generate summary_har.json.")

    # Figure 2 — require ablation_theta.json from ablation_study.py
    ablation_path = os.path.join(CFG.RESULTS_DIR, "ablation_theta.json")
    ablation = _load_json(ablation_path)
    if ablation:
        print("\n[Figure 2] Ablation: theta_low x theta_high")
        plot_figure2(ablation, out_dir)
    else:
        print("Run ablation_study.py first to generate ablation_theta.json.")

    # Figure 3 — require scalability.json from scalability_study.py
    scale_path = os.path.join(CFG.RESULTS_DIR, "scalability.json")
    scale = _load_json(scale_path)
    if scale:
        print("\n[Figure 3] Scalability vs N")
        plot_figure3(scale, out_dir)
    else:
        print("Run scalability_study.py first to generate scalability.json.")


if __name__ == "__main__":
    main()
