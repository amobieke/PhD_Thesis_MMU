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
}
LABELS = {
    "bwa_fl":      "BWA-FL (Ours)",
    "fedavg":      "FedAvg",
    "fedprox":     "FedProx",
    "fedavg_topk": "FedAvg + Top-K (ρ=0.5)",
}
LINESTYLES = {
    "bwa_fl":      "-",
    "fedavg":      "--",
    "fedprox":     "-.",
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
    Two-panel figure: accuracy and network lifetime vs θ.

    ablation: {theta (float key as str): {"accuracy": float, "lifetime": float, ...}}
    """
    thetas     = sorted(float(k) for k in ablation)
    accuracies = [ablation[str(t)]["accuracy"] * 100 for t in thetas]
    lifetimes  = [ablation[str(t)]["lifetime"]        for t in thetas]
    acc_errs   = [ablation[str(t)].get("accuracy_std", 0) * 100 for t in thetas]
    life_errs  = [ablation[str(t)].get("lifetime_std", 0)        for t in thetas]

    # θ=0.3 is the default/best — highlight it
    best_idx = thetas.index(0.3) if 0.3 in thetas else int(np.argmax(lifetimes))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))

    # Accuracy panel
    ax1.errorbar(thetas, accuracies, yerr=acc_errs,
                 fmt="o-", color="#1f77b4", linewidth=2, markersize=7,
                 capsize=4, elinewidth=1.2)
    ax1.axvline(thetas[best_idx], color="red", linestyle="--",
                linewidth=1.3, alpha=0.65, label=f"Default θ={thetas[best_idx]}")
    ax1.set_xlabel("Compression Threshold θ")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_xticks(thetas)
    ax1.set_title("(a) Accuracy vs θ")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    # Lifetime panel
    ax2.errorbar(thetas, lifetimes, yerr=life_errs,
                 fmt="s-", color="#d62728", linewidth=2, markersize=7,
                 capsize=4, elinewidth=1.2)
    ax2.axvline(thetas[best_idx], color="red", linestyle="--",
                linewidth=1.3, alpha=0.65, label=f"Default θ={thetas[best_idx]}")
    ax2.set_xlabel("Compression Threshold θ")
    ax2.set_ylabel("Network Lifetime (rounds to 50 % survival)")
    ax2.set_xticks(thetas)
    ax2.set_title("(b) Network Lifetime vs θ")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle(
        f"Figure 2 — Ablation: Compression Threshold θ (N={CFG.NUM_CLIENTS}, HAR)",
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, "figure2_ablation_theta", out_dir)


# ── Figure 3 — Scalability ────────────────────────────────────────────────────

def plot_figure3(scalability: dict, out_dir: str) -> None:
    """
    Bar chart: BWA-FL network lifetime improvement (%) over FedAvg vs N.

    scalability: {N (int key as str): {"bwa_fl": float, "fedavg": float}}
    """
    Ns = sorted(int(k) for k in scalability)
    improvements = [
        (scalability[str(n)]["bwa_fl"] / scalability[str(n)]["fedavg"] - 1.0) * 100
        for n in Ns
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x_pos = range(len(Ns))
    bars = ax.bar(
        x_pos, improvements,
        color="#1f77b4", edgecolor="white", linewidth=0.8, width=0.5,
    )
    for bar, pct in zip(bars, improvements):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"+{pct:.0f}%",
            ha="center", va="bottom", fontsize=12,
            fontweight="bold", color="#1f77b4",
        )

    ax.set_xticks(list(x_pos))
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("Number of IoT Nodes (N)")
    ax.set_ylabel("Lifetime Improvement over FedAvg (%)")
    ax.set_title("Figure 3 — Scalability: BWA-FL Lifetime Gain vs N (HAR)")
    ax.set_ylim(0, max(improvements) * 1.3)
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

    # Figure 1 & 4 — require summary.json from main.py
    summary_path = os.path.join(CFG.RESULTS_DIR, "summary.json")
    summary = _load_json(summary_path)
    if summary:
        print("\n[Figure 1] Node survival curve")
        plot_figure1(summary, out_dir)
        print("\n[Figure 4] Accuracy convergence")
        plot_figure4(summary, out_dir)
    else:
        print("Run main.py first to generate summary.json.")

    # Figure 2 — require ablation_theta.json from ablation_study.py
    ablation_path = os.path.join(CFG.RESULTS_DIR, "ablation_theta.json")
    ablation = _load_json(ablation_path)
    if ablation:
        # Keys are stored as strings; normalise to float-keyed
        ablation = {str(float(k)): v for k, v in ablation.items()}
        print("\n[Figure 2] Ablation: θ")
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
