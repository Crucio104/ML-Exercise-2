"""
Benchmark Task 2 AI: A* vs UCS vs GBFS al crescere della dimensione del labirinto
(da 9x9 fino a 50x50 e 100x100) + generazione grafici in inglese.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from task2_maze.ai.gen_maze import gen_maze
from task2_maze.ai.search import astar, gbfs, ucs

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


def main() -> None:
    res_dir = Path("task2_maze/results")
    plot_dir = res_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    sizes = [9, 15, 25, 51, 101]  # dispari per griglia DFS pulita (51~50x50, 101~100x100)
    seeds = [1, 2, 3, 4, 5]
    algos = [("A*", astar), ("UCS", ucs), ("GBFS", gbfs)]

    rows = []
    for sz in sizes:
        for seed in seeds:
            grid, start, goal = gen_maze(sz, sz, seed=seed)
            for name, fn in algos:
                r = fn(grid, start, goal)
                assert r.found, f"Path not found on {sz}x{sz} seed={seed}"
                rows.append({
                    "maze_size": f"{sz}x{sz}",
                    "size_int": sz,
                    "seed": seed,
                    "algorithm": name,
                    "path_cost": r.path_cost,
                    "expanded_nodes": r.expanded_nodes,
                    "run_time_ms": round(r.run_time_s * 1000.0, 4),
                })

    csv_path = res_dir / "benchmark_maze_ai.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    print("=== Summary (Mean over 5 seeds) ===")
    summary = df.groupby(["size_int", "maze_size", "algorithm"], as_index=False)[
        ["path_cost", "expanded_nodes", "run_time_ms"]
    ].mean()
    print(summary.to_string(index=False))

    # Plot 1: Path Cost, Expanded Nodes, Run Time vs Maze Size (in English)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    size_labels = [f"{s}x{s}" for s in sizes]
    x = np.arange(len(sizes))
    styles = {
        "A*": ("#1f77b4", "-o"),
        "UCS": ("#2ca02c", "--s"),
        "GBFS": ("#d62728", "-.^"),
    }

    for alg in ["A*", "UCS", "GBFS"]:
        sub = summary[summary["algorithm"] == alg].sort_values("size_int")
        c, fmt = styles[alg]
        axes[0].plot(x, sub["path_cost"], fmt, color=c, label=alg, linewidth=1.8)
        axes[1].plot(x, sub["expanded_nodes"], fmt, color=c, label=alg, linewidth=1.8)
        axes[2].plot(x, sub["run_time_ms"], fmt, color=c, label=alg, linewidth=1.8)

    axes[0].set_title("Mean Path Cost")
    axes[0].set_ylabel("Path cost (# moves)")
    axes[1].set_title("Mean Expanded Nodes (Log Scale)")
    axes[1].set_ylabel("Expanded nodes")
    axes[1].set_yscale("log")
    axes[2].set_title("Mean Run Time (Log Scale)")
    axes[2].set_ylabel("Run time (ms)")
    axes[2].set_yscale("log")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(size_labels)
        ax.set_xlabel("Maze size")
        ax.grid(alpha=0.3, which="both")
        ax.legend()

    fig.tight_layout()
    fig.savefig(plot_dir / "maze_search_comparison.png", dpi=300)
    plt.close(fig)

    # Plot 2: Visual example of a 15x15 maze with loops showing A* (optimal) vs GBFS (suboptimal)
    grid_ex, s_ex, g_ex = gen_maze(15, 15, seed=3)
    res_a = astar(grid_ex, s_ex, g_ex)
    res_g = gbfs(grid_ex, s_ex, g_ex)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, res, title in [
        (ax1, res_a, f"A* (Optimal): cost={res_a.path_cost}, exp={res_a.expanded_nodes}"),
        (ax2, res_g, f"GBFS (Suboptimal): cost={res_g.path_cost}, exp={res_g.expanded_nodes}"),
    ]:
        ax.imshow(grid_ex, cmap="Greys", origin="upper")
        ys = [p[0] for p in res.path]
        xs = [p[1] for p in res.path]
        ax.plot(xs, ys, color="#1f77b4" if res.algorithm == "astar" else "#d62728", linewidth=2.5)
        ax.scatter([s_ex[1]], [s_ex[0]], color="green", s=80, zorder=5, label="Start")
        ax.scatter([g_ex[1]], [g_ex[0]], color="gold", edgecolor="black", s=90, zorder=5, label="Goal")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(plot_dir / "maze_paths_example.png", dpi=300)
    plt.close(fig)
    print(f"\nSaved CSV to {csv_path} and plots to {plot_dir}")


if __name__ == "__main__":
    main()
