"""
Esecuzione online in MuJoCo del Task 2 (Maze Navigation con Ant 8-DOF) - Slide 19:
1) Known Maze: A* pianifica sulla mappa nota; l'Ant esegue un passo alla volta,
   viene localizzato sulla griglia dopo ogni azione e ripianifica se non è nella cella attesa.
2) Unknown Maze: l'Ant percepisce solo i muri adiacenti alla cella corrente;
   pianifica con A* assumendo libere le celle sconosciute e ripianifica quando scopre un muro.
"""

import csv
import pickle
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
import torch

from task1_sokoban.ml.eval_push_mujoco import save_mp4
from task2_maze.ai.gen_maze import DIRS, gen_maze
from task2_maze.ai.search import astar
from task2_maze.ml.eval_ant_mujoco import build_ant_mjcf, encode_ant_state
from task2_maze.ml.train_ant_policy import AntMLP

CELL_SIZE = 0.75  # 1 cella = 0.75 m (dentro il range 0.5-1.0 m del dataset)


def cell_to_xy(r: int, c: int, rows: int, cols: int) -> np.ndarray:
    x = (c - (cols - 1) / 2.0) * CELL_SIZE
    y = ((rows - 1) / 2.0 - r) * CELL_SIZE
    return np.array([x, y], dtype=float)


def xy_to_cell(xy: np.ndarray, rows: int, cols: int) -> Tuple[int, int]:
    c = int(round(xy[0] / CELL_SIZE + (cols - 1) / 2.0))
    r = int(round((rows - 1) / 2.0 - xy[1] / CELL_SIZE))
    r = max(0, min(rows - 1, r))
    c = max(0, min(cols - 1, c))
    return (r, c)


def build_maze_worldbody(grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> str:
    rows, cols = grid.shape
    wall_h = 0.35
    parts = []
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] == 1:
                wx, wy = cell_to_xy(r, c, rows, cols)
                parts.append(
                    f'<geom type="box" pos="{wx:.3f} {wy:.3f} {wall_h/2:.3f}" '
                    f'size="{CELL_SIZE*0.48:.3f} {CELL_SIZE*0.48:.3f} {wall_h/2:.3f}" rgba="0.75 0.35 0.1 1"/>'
                )
    sx, sy = cell_to_xy(*start, rows, cols)
    gx, gy = cell_to_xy(*goal, rows, cols)
    parts.append(f'<geom type="cylinder" pos="{sx:.3f} {sy:.3f} 0.005" size="0.14 0.005" contype="0" conaffinity="0" rgba="0.1 0.5 0.9 0.6"/>')
    parts.append(f'<geom type="cylinder" pos="{gx:.3f} {gy:.3f} 0.005" size="0.18 0.005" contype="0" conaffinity="0" rgba="0.2 0.9 0.2 0.7"/>')
    return "\n".join(parts)


def run_online_episode(
    grid: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    mlp: AntMLP,
    scaler,
    unknown_maze: bool = False,
    max_actions: int = 80,
    video_path: Path | None = None,
) -> dict:
    rows, cols = grid.shape
    optimal_plan = astar(grid, start, goal)
    optimal_len = optimal_plan.path_cost

    start_xy = cell_to_xy(*start, rows, cols)
    mjcf = build_ant_mjcf(
        extra_worldbody=build_maze_worldbody(grid, start, goal),
        floor_size=max(rows, cols) * CELL_SIZE,
        start_pos=tuple(start_xy),
    )
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    data.qpos[7:15] = [0.03, 0.15, -0.02, 0.15, 0.02, 0.15, -0.03, 0.15]
    mujoco.mj_forward(model, data)

    fps = 25
    frame_skip = int(round(1.0 / fps / model.opt.timestep))
    renderer = mujoco.Renderer(model, height=480, width=640) if video_path else None
    if renderer is not None:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.0, 0.0, 0.0]
        camera.distance = max(rows, cols) * CELL_SIZE * 1.3
        camera.azimuth = 90
        camera.elevation = -70

    frames = []
    rng = np.random.default_rng(123)

    # Belief grid per Unknown Maze: bordi noti come muri (1), interno inizialmente assunto libero (0)
    if unknown_maze:
        belief = np.zeros_like(grid)
        belief[0, :] = 1
        belief[-1, :] = 1
        belief[:, 0] = 1
        belief[:, -1] = 1
    else:
        belief = grid

    def sense_neighbors(cell: Tuple[int, int]) -> None:
        if not unknown_maze:
            return
        r, c = cell
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                belief[nr, nc] = grid[nr, nc]

    cur_cell = start
    sense_neighbors(cur_cell)

    plan_res = astar(belief, cur_cell, goal)
    first_plan_len = plan_res.path_cost
    replans = 0
    executed_actions = 0
    dist_travelled = 0.0
    prev_xy = data.body("ant").xpos[:2].copy()

    while cur_cell != goal and executed_actions < max_actions:
        if not plan_res.found or len(plan_res.path) < 2:
            break

        next_cell = plan_res.path[1]
        # Se nella modalità unknown il prossimo passo è un muro scoperto adesso, ripianifica subito
        if unknown_maze and grid[next_cell] == 1:
            belief[next_cell] = 1
            plan_res = astar(belief, cur_cell, goal)
            replans += 1
            continue

        target_xy = cell_to_xy(*next_cell, rows, cols)
        executed_actions += 1

        # Esegui la camminata di 1 cella con la policy ML (max 6s = 150 step)
        for step in range(150):
            obs = encode_ant_state(model, data, target_xy)
            if obs[0] < 0.12:
                break
            obs_s = scaler.transform(obs.reshape(1, -1))
            with torch.no_grad():
                ctrl = mlp(torch.from_numpy(obs_s).float()).numpy()[0]
            if np.linalg.norm(obs[6:8]) < 0.04 and step > 5:
                ctrl = ctrl + rng.normal(0, 0.12, size=8)
            data.ctrl[:] = np.clip(ctrl, -1.0, 1.0)
            mujoco.mj_step(model, data, frame_skip)

            cur_xy = data.body("ant").xpos[:2].copy()
            dist_travelled += float(np.linalg.norm(cur_xy - prev_xy))
            prev_xy = cur_xy

            if renderer is not None:
                renderer.update_scene(data, camera=camera)
                frames.append(renderer.render())

        # Localizzazione sulla griglia dopo l'azione
        obs_cell = xy_to_cell(data.body("ant").xpos[:2], rows, cols)
        cur_cell = obs_cell
        sense_neighbors(cur_cell)

        # Verifica se occorre ripianificare (cella diversa dall'attesa o muro scoperto sul piano)
        remaining_path = plan_res.path[1:]
        wall_on_path = unknown_maze and any(belief[cell] == 1 for cell in remaining_path)
        if cur_cell != next_cell or wall_on_path:
            replans += 1
            plan_res = astar(belief, cur_cell, goal)
        else:
            # Avanza lungo il piano corrente
            plan_res = type(plan_res)(
                algorithm="astar",
                found=True,
                path=plan_res.path[1:],
                actions=plan_res.actions[1:],
                path_cost=len(plan_res.actions) - 1,
                expanded_nodes=0,
                run_time_s=0.0,
            )

    if renderer is not None:
        renderer.close()
        if frames:
            save_mp4(frames, video_path, fps=fps)

    return {
        "mode": "unknown" if unknown_maze else "known",
        "maze_size": f"{rows}x{cols}",
        "success": cur_cell == goal,
        "optimal_plan_len": optimal_len,
        "first_plan_len": first_plan_len,
        "executed_actions": executed_actions,
        "replans": replans,
        "dist_travelled_m": round(dist_travelled, 3),
        "optimal_dist_m": round(optimal_len * CELL_SIZE, 3),
    }


def main() -> None:
    ckpt = torch.load("task2_maze/ml/best_ant_mlp.pt", map_location="cpu", weights_only=True)
    mlp = AntMLP(ckpt["in_dim"], ckpt["hidden_dims"], ckpt["out_dim"], ckpt["activation"])
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    with open("task2_maze/ml/ant_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    res_dir = Path("task2_maze/results")
    vid_dir = res_dir / "videos"
    plot_dir = res_dir / "plots"
    vid_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    tests = [
        (9, 9, 1, True),
        (9, 9, 2, False),
        (9, 9, 3, False),
        (11, 11, 1, False),
        (11, 11, 2, False),
    ]

    rows = []
    for r, c, seed, rec in tests:
        grid, start, goal = gen_maze(r, c, seed=seed)
        for unk in (False, True):
            vpath = vid_dir / (f"ant_maze_{'unknown' if unk else 'known'}.mp4") if rec else None
            out = run_online_episode(grid, start, goal, mlp, scaler, unknown_maze=unk, max_actions=70, video_path=vpath)
            out["seed"] = seed
            rows.append(out)
            print(
                f"[{out['maze_size']} seed={seed}] {out['mode']:7s} | succ={str(out['success']):5s} | "
                f"exec={out['executed_actions']:2d} (opt={out['optimal_plan_len']:2d}) | replans={out['replans']:2d} | "
                f"dist={out['dist_travelled_m']:.2f}m (opt={out['optimal_dist_m']:.2f}m)",
                flush=True,
            )

    csv_path = res_dir / "online_maze_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    print("\n=== Summary Online Maze Execution ===")
    print(df.groupby("mode")[["success", "executed_actions", "optimal_plan_len", "replans", "dist_travelled_m", "optimal_dist_m"]].mean().to_string())

    # Plot in English
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    summary = df.groupby("mode", as_index=False)[["executed_actions", "optimal_plan_len", "replans"]].mean()
    x = np.arange(len(summary))
    w = 0.35
    ax1.bar(x - w / 2, summary["optimal_plan_len"], w, label="Optimal plan length", color="#2ca02c")
    ax1.bar(x + w / 2, summary["executed_actions"], w, label="Executed actions (online)", color="#1f77b4")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Known Maze", "Unknown Maze"])
    ax1.set_ylabel("# Actions")
    ax1.set_title("Online Execution: Executed Actions vs Optimal Plan")
    ax1.grid(alpha=0.3, axis="y")
    ax1.legend()

    ax2.bar(x, summary["replans"], width=0.45, color=["#ff7f0e", "#d62728"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Known Maze", "Unknown Maze"])
    ax2.set_ylabel("Mean # Replans")
    ax2.set_title("Mean Number of Replans per Episode")
    ax2.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(plot_dir / "online_maze_comparison.png", dpi=300)
    plt.close(fig)
    print(f"\nSaved {csv_path} and plots in {plot_dir}")


if __name__ == "__main__":
    main()
