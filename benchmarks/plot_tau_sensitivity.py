"""Figures for τ sensitivity analysis on the LoCoMo dataset.

Reads `paper/experiments/tau_sensitivity_data.json` and generates:
  1. tau_forgetting_curve.png — forgotten count + avg age vs τ
  2. tau_score_distribution.png — score histogram per τ value
  3. tau_status_by_age.png — scatter of memory age vs score, colored by status
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


def plot_forgetting_curve(data: dict, out_dir: str):
    """Forgotten count and avg memory age vs τ."""
    tau_sweep = data.get("tau_sweep", [])
    if not tau_sweep:
        return

    taus = [p["tau"] for p in tau_sweep]
    forgotten = [p["n_forgotten"] for p in tau_sweep]
    ages = [
        p.get("avg_forgotten_age_days", 0.0) if p.get("n_forgotten", 0) else np.nan
        for p in tau_sweep
    ]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_bar = "#4472C4"
    color_line = "#ED7D31"

    ax1.bar(taus, forgotten, width=0.025, color=color_bar, alpha=0.7, label="Forgotten count")
    ax1.set_xlabel("τ (forgetting threshold)")
    ax1.set_ylabel("Forgotten memories", color=color_bar)
    ax1.tick_params(axis="y", labelcolor=color_bar)

    ax2 = ax1.twinx()
    ax2.plot(taus, ages, "o-", color=color_line, linewidth=2, markersize=6,
             label="Avg forgotten age")
    ax2.set_ylabel("Avg forgotten age (days)", color=color_line)
    ax2.tick_params(axis="y", labelcolor=color_line)

    # Vertical line at default τ=0.20
    ax1.axvline(x=0.20, color="gray", linestyle="--", alpha=0.5, linewidth=1)
    ax1.text(0.205, ax1.get_ylim()[1] * 0.95, "default τ=0.20", fontsize=9,
             color="gray", va="top")

    eval_time = data.get("config", {}).get("evaluation_time", "fixed evaluation time")
    ax1.set_title(f"τ Sensitivity: Forgetting vs Threshold (LoCoMo, eval={eval_time[:10]})")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fmt, ext in [("png", "png"), ("pdf", "pdf")]:
        fig.savefig(out / f"tau_forgetting_curve.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def plot_score_distribution(data: dict, out_dir: str):
    """Violin/box plot of S(m) scores per τ value."""
    details = data.get("memory_details", [])
    if not details:
        return

    # Group scores by tau
    tau_values = sorted(set(d["tau"] for d in details))
    scores_by_tau = {t: [d["score"] for d in details if d["tau"] == t] for t in tau_values}

    fig, ax = plt.subplots(figsize=(10, 5))

    positions = list(range(len(tau_values)))
    violin_data = [scores_by_tau[t] for t in tau_values]

    parts = ax.violinplot(violin_data, positions=positions, showmeans=True,
                          showmedians=True, widths=0.7)

    for pc in parts["bodies"]:
        pc.set_facecolor("#4472C4")
        pc.set_alpha(0.6)

    parts["cmeans"].set_color("#ED7D31")
    parts["cmedians"].set_color("#D32F2F")

    # Forgetting threshold line
    ax.axhline(y=0.20, color="red", linestyle="--", alpha=0.4, linewidth=1.5,
               label="default τ=0.20")

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{t:.2f}" for t in tau_values])
    ax.set_xlabel("τ (forgetting threshold)")
    ax.set_ylabel("S(m) score")
    eval_time = data.get("config", {}).get("evaluation_time", "fixed evaluation time")
    ax.set_title(f"Score Distribution by τ Value (LoCoMo, eval={eval_time[:10]})")
    ax.legend()

    fig.tight_layout()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fmt, ext in [("png", "png"), ("pdf", "pdf")]:
        fig.savefig(out / f"tau_score_distribution.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def plot_status_by_age(data: dict, out_dir: str):
    """Scatter: memory age vs S(m) score, colored by status."""
    details = data.get("memory_details", [])
    if not details:
        return

    # Use a single tau value (default τ=0.20) for the scatter
    default_tau = 0.20
    subset = [d for d in details if d["tau"] == default_tau]
    if not subset:
        # Fall back to first tau with forgotten > 0
        for t in sorted(set(d["tau"] for d in details)):
            sub = [d for d in details if d["tau"] == t and d["status"] == "forgotten"]
            if sub:
                default_tau = t
                subset = [d for d in details if d["tau"] == t]
                break

    ages = [d["age_days"] for d in subset]
    scores = [d["score"] for d in subset]
    statuses = [d["status"] for d in subset]

    color_map = {"active": "#2E7D32", "forgotten": "#C62828",
                 "historical": "#F9A825", "archived": "#6A1B9A"}

    fig, ax = plt.subplots(figsize=(9, 6))

    for status in ["active", "forgotten", "historical", "archived"]:
        idx = [i for i, s in enumerate(statuses) if s == status]
        if not idx:
            continue
        ax.scatter([ages[i] for i in idx], [scores[i] for i in idx],
                   c=color_map.get(status, "#999"), label=status,
                   alpha=0.5, s=8, edgecolors="none")

    # Recency decay curve overlay
    age_range = np.linspace(0, max(ages) + 10, 200)
    # γ·R(t) = γ · exp(-0.05 * days), recency contribution to S(m)
    recency_contribution = 0.25 * np.exp(-0.05 * age_range)
    ax.plot(age_range, recency_contribution, "k--", linewidth=1, alpha=0.4,
            label="γ·R(t)=0.25·exp(-0.05·days)")

    # Forgetting threshold line
    ax.axhline(y=default_tau, color="red", linestyle="--", alpha=0.5, linewidth=1,
               label=f"τ={default_tau:.2f}")

    ax.set_xlabel("Memory age (days since last session)")
    ax.set_ylabel("S(m) score")
    eval_time = data.get("config", {}).get("evaluation_time", "fixed evaluation time")
    ax.set_title(f"Memory Age vs Score (τ={default_tau:.2f}, eval={eval_time[:10]})")
    ax.legend(markerscale=2, loc="upper right")

    fig.tight_layout()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fmt, ext in [("png", "png"), ("pdf", "pdf")]:
        fig.savefig(out / f"tau_status_by_age.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)


def main(input_path: str = "paper/experiments/tau_sensitivity_data.json",
         output_dir: str = "paper/figures"):
    path = Path(input_path)
    if not path.exists():
        print(f"Error: {input_path} not found. Run tau_sensitivity_runner first.")
        return

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    print(f"Plotting τ sensitivity figures from {path}")

    plot_forgetting_curve(data, output_dir)
    print(f"  Wrote {output_dir}/tau_forgetting_curve.png")

    plot_score_distribution(data, output_dir)
    print(f"  Wrote {output_dir}/tau_score_distribution.png")

    plot_status_by_age(data, output_dir)
    print(f"  Wrote {output_dir}/tau_status_by_age.png")


if __name__ == "__main__":
    main()
