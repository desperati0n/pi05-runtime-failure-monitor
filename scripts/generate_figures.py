"""Reproducibly generate the pi0.5 runtime monitor & rollback causal eval figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
    }
)


def make_fig3_pi05_monitor() -> None:
    d = json.loads((RESULTS_DIR / "pi05_monitor_dsrl_paired.json").read_text(encoding="utf-8"))
    tasks = ["coffee-push-v3", "push-back-v3", "sweep-into-v3", "peg-unplug-side-v3", "bin-picking-v3"]
    labels = ["coffee-\npush", "push-\nback", "sweep-\ninto", "peg-\nunplug", "bin-\npicking", "Pooled\n(N=125)"]

    base_sr = [d["per_task"][t]["base_sr"] * 100 for t in tasks] + [d["pooled_5tasks_n125"]["base_sr"] * 100]
    dsrl_sr = [d["per_task"][t]["dsrl_sr"] * 100 for t in tasks] + [d["pooled_5tasks_n125"]["dsrl_sr"] * 100]
    det_tpr = [d["per_task"][t]["online_det_tpr"] * 100 for t in tasks] + [d["pooled_5tasks_n125"]["online_det_tpr"] * 100]
    det_fpr = [d["per_task"][t]["online_det_fpr"] * 100 for t in tasks] + [d["pooled_5tasks_n125"]["online_det_fpr"] * 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5))
    x = np.arange(len(labels))
    w = 0.34

    b1 = ax1.bar(x - w / 2, det_tpr, w, label="Online Failure Detection TPR (%)", color="#059669", edgecolor="#065F46", lw=0.6)
    ax1.bar(x + w / 2, det_fpr, w, label="Online False Alarm FPR (%)", color="#F59E0B", edgecolor="#B45309", lw=0.6)
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065F46")
    ax1.axvline(4.5, color="#CBD5E1", linestyle=":", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. 0.27M Frozen-VLM Online Failure Monitor (Cal AUROC=0.950)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")

    b3 = ax2.bar(x - w / 2, base_sr, w, label="Frozen π0.5 Base (H=10)", color="#94A3B8", edgecolor="#475569", lw=0.6)
    b4 = ax2.bar(x + w / 2, dsrl_sr, w, label="Detect + DSRL Noise Recovery", color="#2563EB", edgecolor="#1E3A8A", lw=0.6)
    for b in (b3, b4):
        for bar in b:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.axvline(4.5, color="#CBD5E1", linestyle=":", lw=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 104)
    ax2.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Pixel-Exact Rollback Paired Eval (79/79 Zero-Pixel Diff)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.annotate(
        "+40.0pp (R=10, H=0, p=0.0020)",
        xy=(1 + w / 2, 74),
        xytext=(1.85, 92),
        fontsize=8,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#2563EB", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.1),
    )
    ax2.annotate(
        "Pooled +9.6pp (p=0.0042)\nOther 4 tasks: 4/48 (8.3%) rescued",
        xy=(5 + w / 2, 58),
        xytext=(2.55, 76),
        fontsize=7.8,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEFCE8", edgecolor="#CA8A04", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#CA8A04", lw=1.0),
    )
    ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    fig.suptitle(
        "Frozen π0.5 (2.3B): Detection Is Reliable Across Tasks (91.7% TPR), While Noise-Space Recovery Is Task-Specific",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(ASSETS_DIR / "fig3_pi05_monitor_and_recovery.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig3_pi05_monitor()
    print("Generated pi0.5 monitor figure in", ASSETS_DIR)
