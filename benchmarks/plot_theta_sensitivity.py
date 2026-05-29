"""Plotting for the θ sensitivity analysis (Issue #14).

Renders two figures from theta_sensitivity_data.json. Figure numbers
align with the paper §5.4:

  Figure 6 (theta_arbitration_grid.png):
    Synthetic θ × Δ replace-fraction heatmap. Shows the crisp phase
    transition: cells where Δ > θ go to *replace* (yellow), cells where
    Δ ≤ θ go to *downgrade* (purple). The boundary along the diagonal
    Δ = θ is what θ controls.

  Figure 7 (theta_vs_cra_pcs.png):
    PAB-noise=0 sweep. CRA-F1 (left axis), PCS (right axis), and
    state-transition counts (bars). Curves are flat because PAB inputs
    sit far above the operating boundary identified in Figure 6.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load(input_path: str) -> dict:
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_theta_vs_cra_pcs(data: dict, out_path: str) -> None:
    """Figure 7: noise=0 sweep, CRA-F1 + PCS vs θ."""
    points = data["noise_levels"]["0.00"]
    thetas = [p["theta"] for p in points]
    cra_f1 = [p["cra_f1"] for p in points]
    pcs = [p["pcs"] for p in points]
    n_arch = [p["n_archived"] for p in points]
    n_hist = [p["n_historical"] for p in points]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    color1 = "tab:blue"
    color2 = "tab:red"
    color3 = "tab:gray"
    color4 = "tab:green"

    ax1.plot(thetas, cra_f1, color=color1, marker="o", linewidth=2, label="CRA-F1")
    ax1.set_xlabel(r"$\theta$ (state transition threshold)", fontsize=12)
    ax1.set_ylabel("CRA-F1 (left axis)", color=color1, fontsize=12)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(thetas, pcs, color=color2, marker="s", linewidth=2, label="PCS")
    ax2.set_ylabel("PCS (right axis)", color=color2, fontsize=12)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(-0.02, 1.02)

    # State-transition counts as faint bars on a third (hidden) axis
    ax3 = ax1.twinx()
    ax3.spines["right"].set_position(("outward", 60))
    width = (thetas[1] - thetas[0]) * 0.4 if len(thetas) > 1 else 0.01
    bar_offsets = [t for t in thetas]
    ax3.bar([t - width / 2 for t in bar_offsets], n_arch, width=width,
            color=color3, alpha=0.4, label="archived count")
    ax3.bar([t + width / 2 for t in bar_offsets], n_hist, width=width,
            color=color4, alpha=0.4, label="historical count")
    ax3.set_ylabel("State-transition counts (bars)", fontsize=11, color="dimgray")
    ax3.tick_params(axis="y", labelcolor="dimgray")

    ax1.axvline(0.10, color="black", linestyle="--", alpha=0.4)
    ax1.text(0.105, 0.05, "default θ = 0.1", fontsize=10, color="black", alpha=0.7)

    plt.title(r"$\theta$ sensitivity on PAB v2 (noise = 0): "
              r"CRA-F1, PCS, and state-transition counts",
              fontsize=13, fontweight="bold")
    fig.tight_layout()

    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = out_path.replace(".png", ".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"✓ Figure 7 saved: {out_path}")


def plot_theta_arbitration_grid(data: dict, out_path: str) -> None:
    """Figure 6: heat-map of replace fraction across θ × Δ.

    The cleanest empirical demonstration of θ's effect: for each pair
    (θ, Δ) we ran 30 synthetic conflict pairs whose salience gap was Δ.
    The cell value is the fraction that took the *replace* branch.
    Δ > θ ⇒ near 1.0 (resolver replaces); Δ ≤ θ ⇒ 0.0 (downgrades).
    """
    grid = data.get("synthetic_arbitration_grid", [])
    if not grid:
        print("  (no synthetic arbitration grid in JSON; skipping Figure 6)")
        return

    thetas = sorted({r["theta"] for r in grid})
    gaps = sorted({r["gap"] for r in grid})
    by_pair = {(r["theta"], r["gap"]): r for r in grid}

    matrix = []
    for t in thetas:
        row = []
        for g in gaps:
            r = by_pair.get((t, g))
            row.append((r["n_replace"] / r["n_pairs"]) if r and r["n_pairs"] > 0 else 0.0)
        matrix.append(row)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(matrix, aspect="auto", origin="lower",
                   cmap="viridis", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(gaps)))
    ax.set_xticklabels([f"{g:.2f}" for g in gaps])
    ax.set_yticks(range(len(thetas)))
    ax.set_yticklabels([f"{t:.2f}" for t in thetas])
    ax.set_xlabel(r"Salience gap $\Delta = S(m_{new}) - S(m_{old})$", fontsize=12)
    ax.set_ylabel(r"Threshold $\theta$", fontsize=12)
    ax.set_title("Replace-branch fraction by ($\\theta$, $\\Delta$)\n"
                 "(yellow = always replace, purple = always downgrade)",
                 fontsize=13, fontweight="bold")

    # Annotate each cell.
    for i in range(len(thetas)):
        for j in range(len(gaps)):
            ax.text(j, i, f"{matrix[i][j]:.2f}",
                    ha="center", va="center",
                    color="white" if matrix[i][j] < 0.5 else "black",
                    fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Fraction of pairs going to replace branch")

    fig.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = out_path.replace(".png", ".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.close()
    print(f"✓ Figure 6 saved: {out_path}")


def main(input_path: str = "paper/experiments/theta_sensitivity_data.json",
         output_dir: str = "paper/figures"):
    """Generate Figures 6 and 7 from theta_sensitivity_data.json.

    Args:
        input_path: JSON written by benchmarks/theta_sensitivity_runner.py.
        output_dir: Directory where the two PNG/PDFs are written.
    """
    if not os.path.exists(input_path):
        print(f"Error: data file not found: {input_path}")
        print("Run benchmarks/theta_sensitivity_runner.py first.")
        return

    print(f"Loading {input_path}...")
    data = _load(input_path)

    os.makedirs(output_dir, exist_ok=True)

    # Figure 6 first (the conceptual one that the paper introduces first)
    plot_theta_arbitration_grid(
        data,
        os.path.join(output_dir, "theta_arbitration_grid.png"),
    )
    plot_theta_vs_cra_pcs(
        data,
        os.path.join(output_dir, "theta_vs_cra_pcs.png"),
    )

    print()
    print(f"Done. Figures in {output_dir}.")


if __name__ == "__main__":
    main()
