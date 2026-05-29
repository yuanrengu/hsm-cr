# plot_long_horizon.py
"""
Generate visualizations for long-horizon experiment results.

Creates 3 plots:
1. Active Memory Pool Size vs Round (HSM-CR converges, baselines grow)
2. Persona Consistency Score vs Round (HSM-CR stable, baselines degrade)
3. Memory Status Distribution over time (HSM-CR only)
"""

import json
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend


def load_data(json_path: str):
    """Load experiment data from JSON."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def plot_active_pool_size(data, output_dir):
    """Plot 1: Active memory pool size vs round.

    Vector Memory and Hierarchical Memory produce identical active-pool sizes
    (both grow linearly from 10 to 150), so they are merged into a single
    ``Vector / HM'' line to avoid fully overlapping curves.
    """
    plt.figure(figsize=(10, 6))

    for method, metrics in data.items():
        rounds = [m['round'] for m in metrics]
        active_counts = [m['active_count'] for m in metrics]

        if method == 'HSM-CR':
            plt.plot(rounds, active_counts, label='HSM-CR',
                     linestyle='-', linewidth=2.5, marker='o', markersize=4)
        elif method == 'Vector Memory':
            # Merge Vector Memory + Hierarchical Memory (identical values)
            plt.plot(rounds, active_counts, label='Vector Memory / Hierarchical Memory',
                     linestyle='--', linewidth=2.0, marker='s', markersize=4,
                     color='#ED7D31')
        # Hierarchical Memory skipped — identical to Vector Memory

    plt.xlabel('Round Number', fontsize=12)
    plt.ylabel('Active Memory Count', fontsize=12)
    plt.title('Active Memory Pool Growth Over Time', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    png_path = os.path.join(output_dir, 'active_pool_size.png')
    pdf_path = os.path.join(output_dir, 'active_pool_size.pdf')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()

    print(f"✓ Plot 1 saved: {png_path}")


def plot_persona_consistency(data, output_dir):
    """Plot 2: Persona Consistency Score vs round.

    Vector Memory and Hierarchical Memory produce identical PCS values, so
    they are merged into a single ``Vector / HM'' line.  The y-axis is
    zoomed to 98--101 % so the small PCS degradation of the storage-only
    baselines is actually visible.
    """
    plt.figure(figsize=(10, 6))

    for method, metrics in data.items():
        rounds = [m['round'] for m in metrics]
        pcs_scores = [m['pcs'] for m in metrics]

        if method == 'HSM-CR':
            plt.plot(rounds, pcs_scores, label='HSM-CR',
                     linestyle='-', linewidth=2.5, marker='o', markersize=4)
        elif method == 'Vector Memory':
            plt.plot(rounds, pcs_scores, label='Vector Memory / Hierarchical Memory',
                     linestyle='--', linewidth=2.0, marker='s', markersize=4,
                     color='#ED7D31')
        # Hierarchical Memory skipped — identical to Vector Memory

    plt.xlabel('Round Number', fontsize=12)
    plt.ylabel('Persona Consistency Score (%)', fontsize=12)
    plt.title('Persona Consistency Maintenance Over Time', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.ylim(98, 101)
    plt.tight_layout()

    png_path = os.path.join(output_dir, 'persona_consistency.png')
    pdf_path = os.path.join(output_dir, 'persona_consistency.pdf')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()

    print(f"✓ Plot 2 saved: {png_path}")


def plot_memory_status_distribution(data, output_dir):
    """Plot 3: Memory status distribution over time (HSM-CR only).

    ``archived'' and ``forgotten'' are always zero in this synthetic PAB
    long-horizon scenario and are therefore omitted from the stack; only
    ``active'' and ``historical'' are plotted.
    """
    hsm_metrics = data.get('HSM-CR', [])

    if not hsm_metrics:
        print("⚠ No HSM-CR data found, skipping plot 3")
        return

    rounds = [m['round'] for m in hsm_metrics]
    active = [m['active_count'] for m in hsm_metrics]
    historical = [m['historical_count'] for m in hsm_metrics]

    plt.figure(figsize=(10, 6))

    plt.stackplot(
        rounds,
        active, historical,
        labels=['Active', 'Historical'],
        colors=['#2ecc71', '#3498db'],
        alpha=0.8
    )

    plt.xlabel('Round Number', fontsize=12)
    plt.ylabel('Memory Count', fontsize=12)
    plt.title('HSM-CR Memory Status Distribution Over Time', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    png_path = os.path.join(output_dir, 'memory_status_distribution.png')
    pdf_path = os.path.join(output_dir, 'memory_status_distribution.pdf')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()

    print(f"✓ Plot 3 saved: {png_path}")


def main(input_path: str = 'paper/experiments/long_horizon_data.json',
         output_dir: str = 'paper/figures'):
    """Generate all plots from experiment data.

    Args:
        input_path: Path to long_horizon_data.json produced by
            long_horizon_runner.py. Defaults to the canonical project path.
        output_dir: Directory for output PNG/PDF files. Created if missing.
    """
    if not os.path.exists(input_path):
        print(f"Error: Data file not found: {input_path}")
        print("Please run long_horizon_runner.py first to generate the data.")
        return

    print("Loading experiment data...")
    data = load_data(input_path)

    print(f"Found data for {len(data)} methods")
    for method, metrics in data.items():
        print(f"  - {method}: {len(metrics)} sample points")

    os.makedirs(output_dir, exist_ok=True)

    print("\nGenerating plots...")
    plot_active_pool_size(data, output_dir)
    plot_persona_consistency(data, output_dir)
    plot_memory_status_distribution(data, output_dir)

    print("\n" + "=" * 60)
    print("All plots generated successfully!")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
