"""
Genera i grafici (PNG 300 DPI) per i Report AI e ML del Task 1 (Sokoban)
a partire da benchmark_ai.csv e ml_push_comparison.csv.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
})


def make_ai_plots(out_dir: Path) -> None:
    df = pd.read_csv("task1_sokoban/results/benchmark_ai.csv")
    df["group"] = (
        df["map_size"].astype(str) + "x" + df["map_size"].astype(str)
        + " S" + df["scenario"].astype(str)
        + " B" + df["num_boxes"].astype(str)
    )
    order = [
        "5x5 S1 B1", "5x5 S2 B2", "5x5 S3 B2",
        "10x10 S1 B1", "10x10 S2 B2", "10x10 S3 B2",
        "10x10 S2 B3", "10x10 S3 B3",
    ]
    configs = [
        ("A", "optimal", "Model A - Optimal (LM-cut)", "#1f77b4", "-o"),
        ("A", "satisficing", "Model A - Satisficing (LAMA-first)", "#1f77b4", "--s"),
        ("B", "optimal", "Model B - Optimal (LM-cut)", "#d62728", "-o"),
        ("B", "satisficing", "Model B - Satisficing (LAMA-first)", "#d62728", "--s"),
    ]

    # 1. Runtime & Expanded States vs problem size
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(order))

    for mod, mode, label, color, fmt in configs:
        sub = df[(df["model"] == mod) & (df["planner_mode"] == mode)]
        rt = [sub[sub["group"] == g]["run_time_s"].mean() for g in order]
        ax1.plot(x, rt, fmt, color=color, label=label, linewidth=1.8, markersize=5)

        exp = []
        for g in order:
            s_ok = sub[(sub["group"] == g) & (sub["solved"] == True)]
            exp.append(s_ok["expanded_states"].mean() if len(s_ok) > 0 else np.nan)
        ax2.plot(x, exp, fmt, color=color, label=label, linewidth=1.8, markersize=5)

    ax1.axhline(20.0, color="gray", linestyle=":", linewidth=1.2, label="Time limit (20s)")
    ax1.set_title("Mean Run Time vs Problem Size")
    ax1.set_ylabel("Run time (s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(order, rotation=30, ha="right")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.set_yscale("log")
    ax2.set_title("Mean Expanded States (Solved Instances, Log Scale)")
    ax2.set_ylabel("Expanded states (log)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(order, rotation=30, ha="right")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "ai_scaling_runtime_states.png", dpi=300)
    plt.close(fig)

    # 2. Solved instances & Plan Cost
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    width = 0.2

    for i, (mod, mode, label, color, fmt) in enumerate(configs):
        sub = df[(df["model"] == mod) & (df["planner_mode"] == mode)]
        hatch = "//" if mode == "satisficing" else None
        alpha = 0.65 if mode == "satisficing" else 0.9

        solved_pct = [100.0 * sub[sub["group"] == g]["solved"].mean() for g in order]
        ax1.bar(x + (i - 1.5) * width, solved_pct, width, label=label, color=color, alpha=alpha, hatch=hatch, edgecolor="white")

        costs = []
        for g in order:
            s_ok = sub[(sub["group"] == g) & (sub["solved"] == True)]
            costs.append(s_ok["plan_cost"].mean() if len(s_ok) > 0 else np.nan)
        ax2.plot(x, costs, fmt, color=color, label=label, linewidth=1.8, markersize=5)

    ax1.set_title("Solved Instances within 20s (%)")
    ax1.set_ylabel("Solved (%)")
    ax1.set_ylim(0, 115)
    ax1.set_xticks(x)
    ax1.set_xticklabels(order, rotation=30, ha="right")
    ax1.grid(alpha=0.3, axis="y")
    ax1.legend(loc="lower left")

    ax2.set_title("Mean Plan Cost (Solved Instances)")
    ax2.set_ylabel("Plan cost (# actions)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(order, rotation=30, ha="right")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "ai_cost_and_solved.png", dpi=300)
    plt.close(fig)


def make_ml_plots(out_dir: Path) -> None:
    df = pd.read_csv("task1_sokoban/results/ml_push_comparison.csv")
    df = df.sort_values("test_mse", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    y_pos = np.arange(len(df))

    colors = ["#2ca02c" if i == 0 else "#1f77b4" for i in range(len(df))]
    ax1.barh(y_pos, df["test_mse"], color=colors)
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df["model"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Test MSE (log scale)")
    ax1.set_title("Task 1 ML: Test Set Error (MSE)")
    ax1.grid(alpha=0.3, axis="x", which="both")

    ax2.barh(y_pos, df["train_time_s"], color="#ff7f0e")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Training Time (s)")
    ax2.set_title("Training Time")
    ax2.grid(alpha=0.3, axis="x")

    fig.tight_layout()
    fig.savefig(out_dir / "ml_push_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    out_dir = Path("task1_sokoban/results/plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_ai_plots(out_dir)
    make_ml_plots(out_dir)
    print("Grafici salvati in:", out_dir)
    for p in sorted(out_dir.glob("*.png")):
        print(" -", p)


if __name__ == "__main__":
    main()
