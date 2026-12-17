"""
Executive integrato AI + ML per Task 1 (Sokoban) - Slide 15, punto 5:
- Pianifica con Model B (fast-downward-opt)
- Esegue il piano in MuJoCo un'azione alla volta:
    * turn_left_90 / turn_right_90 -> controller proporzionale in yaw
    * f-move -> controller drive verso la cella target
    * f-push / f-push-to-sink -> policy ML appresa (MLP) + rientro al centro cella
- Il planner/controllore non conosce massa e attrito reali delle casse.
- Dopo ogni azione ricostruisce lo stato simbolico dal simulatore; se differisce
  dall'atteso (es. spinta fallita), ripianifica dallo stato corrente.
"""

import pickle
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
import torch
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import OneshotPlanner, get_environment

from task1_sokoban.ai.generator import DIRS, SokobanInstance, generate_instance
from task1_sokoban.ml.eval_push_mujoco import (
    WHEEL_BASE,
    WHEEL_RADIUS,
    save_mp4,
    wrap_angle,
    yaw_from_rotation,
)
from task1_sokoban.ml.train_push_policy import PushMLP

get_environment().credits_stream = None

CELL_SIZE = 1.0  # 1 cella = 1.00 m (coerente con ML2026_diffdrive_push_dataset)
FACING_YAW = {
    "e": 0.0,
    "n": np.pi / 2,
    "w": np.pi,
    "s": -np.pi / 2,
}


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


def yaw_to_facing(yaw: float) -> str:
    best_d = "e"
    best_err = float("inf")
    for d, dyaw in FACING_YAW.items():
        err = abs(wrap_angle(yaw - dyaw))
        if err < best_err:
            best_err = err
            best_d = d
    return best_d


def diffdrive_ctrl(v_x: float, v_yaw: float) -> Tuple[float, float]:
    w_l = (v_x - v_yaw * WHEEL_BASE / 2.0) / WHEEL_RADIUS
    w_r = (v_x + v_yaw * WHEEL_BASE / 2.0) / WHEEL_RADIUS
    return float(np.clip(w_l, -5.0, 5.0)), float(np.clip(w_r, -5.0, 5.0))


def build_sokoban_mjcf(
    inst: SokobanInstance,
    box_masses: List[float],
    box_frictions: List[float],
) -> str:
    r_xy = cell_to_xy(*inst.robot, inst.rows, inst.cols)
    r_yaw = FACING_YAW[inst.facing]
    q_rob = f"{np.cos(r_yaw / 2):.6f} 0 0 {np.sin(r_yaw / 2):.6f}"

    walls_xml = []
    wall_h = 0.5
    for idx, (r, c) in enumerate(sorted(inst.walls)):
        wx, wy = cell_to_xy(r, c, inst.rows, inst.cols)
        walls_xml.append(
            f'<body name="wall_{idx}" pos="{wx:.3f} {wy:.3f} {wall_h/2:.3f}">'
            f'<geom type="box" size="{CELL_SIZE*0.48:.3f} {CELL_SIZE*0.48:.3f} {wall_h/2:.3f}" rgba="0.45 0.45 0.5 1"/>'
            f"</body>"
        )

    targets_xml = []
    for idx, (r, c) in enumerate(inst.targets):
        tx, ty = cell_to_xy(r, c, inst.rows, inst.cols)
        targets_xml.append(
            f'<geom name="target_{idx+1}" type="box" pos="{tx:.3f} {ty:.3f} 0.02" '
            f'size="0.22 0.22 0.02" contype="0" conaffinity="0" rgba="0.2 0.85 0.2 0.55"/>'
        )

    boxes_xml = []
    excludes_xml = []
    for idx, (r, c) in enumerate(inst.boxes):
        bx, by = cell_to_xy(r, c, inst.rows, inst.cols)
        bname = f"b{idx+1}"
        boxes_xml.append(
            f'<body name="{bname}" pos="{bx:.3f} {by:.3f} 0.15">'
            f'<freejoint name="{bname}_freejoint"/>'
            f'<geom name="{bname}_geom" type="box" size="0.15 0.15 0.15" '
            f'mass="{box_masses[idx]:.3f}" priority="1" friction="{box_frictions[idx]:.3f} 0.001 0.001" '
            f'rgba="0.8 0.5 0.2 1"/>'
            f"</body>"
        )
        excludes_xml.append(f'<exclude body1="left_wheel" body2="{bname}"/>')
        excludes_xml.append(f'<exclude body1="right_wheel" body2="{bname}"/>')

    return f"""
<mujoco model="sokoban_full">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>
    <asset>
      <texture name="grid" type="2d" builtin="checker" rgb1="0.25 0.28 0.35" rgb2="0.32 0.35 0.44"
        width="300" height="300" mark="edge" markrgb=".8 .8 .8"/>
      <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>
    <worldbody>
        <light diffuse=".6 .6 .6" pos="0 0 6" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="12 12 0.1" material="grid_mat" condim="3" friction="1.0 0.001 0.001"/>
        <body name="diffdrive" pos="{r_xy[0]:.3f} {r_xy[1]:.3f} 0.1" quat="{q_rob}">
            <joint type="free" name="root"/>
            <geom type="box" pos="-0.1 0 0" size="0.2 {WHEEL_BASE/2-0.02-0.01} 0.05" rgba="0 0.85 0.2 1" density="1000"/>
            <body name="left_wheel" pos="0 {WHEEL_BASE/2} 0">
                <joint type="hinge" axis="0 1 0" name="left_wheel_joint"/>
                <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="right_wheel" pos="0 {-WHEEL_BASE/2} 0">
                <joint type="hinge" axis="0 1 0" name="right_wheel_joint"/>
                <geom type="cylinder" size="{WHEEL_RADIUS} 0.02" rgba="0.1 0.1 0.1 1" density="500" zaxis="0 1 0"/>
            </body>
            <body name="caster" pos="-0.15 0 -0.05">
                <joint type="ball" name="caster_joint"/>
                <geom type="sphere" size="0.05" rgba="0.5 0.5 0.5 1" density="200"/>
            </body>
        </body>
        {''.join(walls_xml)}
        {''.join(targets_xml)}
        {''.join(boxes_xml)}
    </worldbody>
    <contact>
        {''.join(excludes_xml)}
    </contact>
    <actuator>
        <velocity joint="left_wheel_joint" ctrlrange="-5 5" kv="1.0" name="left_velocity_actuator"/>
        <velocity joint="right_wheel_joint" ctrlrange="-5 5" kv="1.0" name="right_velocity_actuator"/>
    </actuator>
</mujoco>
"""


class SokobanExecutive:
    def __init__(self, inst: SokobanInstance, box_masses: List[float], box_frictions: List[float],
                 mlp: PushMLP, scaler, record_video: bool = True):
        self.inst = inst
        self.mlp = mlp
        self.scaler = scaler
        mjcf = build_sokoban_mjcf(inst, box_masses, box_frictions)
        self.model = mujoco.MjModel.from_xml_string(mjcf)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.record_video = record_video
        self.frames: List[np.ndarray] = []
        self.renderer = mujoco.Renderer(self.model, height=480, width=640) if record_video else None
        if self.renderer is not None:
            self.camera = mujoco.MjvCamera()
            self.camera.lookat[:] = [0.0, 0.0, 0.0]
            self.camera.distance = max(inst.rows, inst.cols) * 1.45
            self.camera.azimuth = 90
            self.camera.elevation = -60

    def _step_sim(self, ctrl: Tuple[float, float], n_steps: int = 4) -> None:
        self.data.ctrl[:] = ctrl
        mujoco.mj_step(self.model, self.data, n_steps)
        if self.renderer is not None:
            self.renderer.update_scene(self.data, camera=self.camera)
            self.frames.append(self.renderer.render())

    def exec_turn(self, target_dir: str, max_steps: int = 100) -> None:
        target_yaw = FACING_YAW[target_dir]
        for _ in range(max_steps):
            yaw = yaw_from_rotation(self.data.body("diffdrive").xmat)
            err = wrap_angle(target_yaw - yaw)
            if abs(err) < 0.03:
                break
            v_yaw = float(np.clip(3.0 * err, -2.5, 2.5))
            self._step_sim(diffdrive_ctrl(0.0, v_yaw))
        self._step_sim((0.0, 0.0), n_steps=4)

    def exec_drive(self, target_cell: Tuple[int, int], facing_dir: str, max_steps: int = 120) -> None:
        target_xy = cell_to_xy(*target_cell, self.inst.rows, self.inst.cols)
        for _ in range(max_steps):
            pos = self.data.body("diffdrive").xpos[:2]
            yaw = yaw_from_rotation(self.data.body("diffdrive").xmat)
            delta = target_xy - pos
            dist = float(np.linalg.norm(delta))
            if dist < 0.04:
                break
            desired_yaw = float(np.arctan2(delta[1], delta[0]))
            yaw_err = wrap_angle(desired_yaw - yaw)
            v_x = float(np.clip(1.8 * dist, 0.15, 0.45)) if abs(yaw_err) < 0.5 else 0.0
            v_yaw = float(np.clip(2.5 * yaw_err, -2.0, 2.0))
            self._step_sim(diffdrive_ctrl(v_x, v_yaw))
        self.exec_turn(facing_dir, max_steps=40)

    def exec_push(self, box_name: str, box_cell: Tuple[int, int], after_cell: Tuple[int, int],
                  facing_dir: str, assumed_mass: float = 1.0, assumed_friction: float = 0.2) -> None:
        target_xy = cell_to_xy(*after_cell, self.inst.rows, self.inst.cols)
        box_cell_xy = cell_to_xy(*box_cell, self.inst.rows, self.inst.cols)

        # Fase 1: esegui la policy ML di spinta (il planner usa massa/attrito nominali!)
        for _ in range(160):  # max 6.4s
            robot_xy = self.data.body("diffdrive").xpos[:2]
            robot_yaw = yaw_from_rotation(self.data.body("diffdrive").xmat)
            box_xy = self.data.body(box_name).xpos[:2]

            robot_box = box_xy - robot_xy
            box_target = target_xy - box_xy
            b_dist = float(np.linalg.norm(box_target))
            if b_dist < 0.05:
                break

            obs = np.array([
                float(np.linalg.norm(robot_box)),
                wrap_angle(float(np.arctan2(robot_box[1], robot_box[0])) - robot_yaw),
                b_dist,
                wrap_angle(float(np.arctan2(box_target[1], box_target[0])) - robot_yaw),
                assumed_mass,
                assumed_friction,
            ], dtype=np.float32)
            obs_s = self.scaler.transform(obs.reshape(1, -1))
            with torch.no_grad():
                ctrl = self.mlp(torch.from_numpy(obs_s).float()).numpy()[0]
            self._step_sim((float(np.clip(ctrl[0], -5, 5)), float(np.clip(ctrl[1], -5, 5))))

        # Fase 2: arretra fino al centro della cella box_cell per riallinearsi alla griglia
        for _ in range(80):
            robot_xy = self.data.body("diffdrive").xpos[:2]
            yaw = yaw_from_rotation(self.data.body("diffdrive").xmat)
            fwd = np.array([np.cos(yaw), np.sin(yaw)])
            signed_err = float(np.dot(box_cell_xy - robot_xy, fwd))
            if abs(signed_err) < 0.04:
                break
            v_x = float(np.clip(1.5 * signed_err, -0.35, 0.35))
            self._step_sim(diffdrive_ctrl(v_x, 0.0))

        self.exec_turn(facing_dir, max_steps=30)

    def read_symbolic_state(self, active_boxes: Dict[str, Tuple[int, int]]) -> Tuple[Tuple[int, int], str, Dict[str, Tuple[int, int]]]:
        r_xy = self.data.body("diffdrive").xpos[:2]
        r_yaw = yaw_from_rotation(self.data.body("diffdrive").xmat)
        r_cell = xy_to_cell(r_xy, self.inst.rows, self.inst.cols)
        r_dir = yaw_to_facing(r_yaw)

        new_boxes = {}
        for bname in active_boxes:
            b_xy = self.data.body(bname).xpos[:2]
            new_boxes[bname] = xy_to_cell(b_xy, self.inst.rows, self.inst.cols)
        return r_cell, r_dir, new_boxes

    def plan(self, r_cell: Tuple[int, int], r_dir: str, box_cells: List[Tuple[int, int]]) -> List[str] | None:
        cur_inst = SokobanInstance(
            rows=self.inst.rows,
            cols=self.inst.cols,
            scenario=self.inst.scenario,
            seed=self.inst.seed,
            walls=self.inst.walls,
            robot=r_cell,
            facing=r_dir,
            boxes=box_cells,
            targets=self.inst.targets,
        )
        reader = PDDLReader()
        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / "cur_b.pddl"
            pfile.write_text(cur_inst.to_pddl("B"))
            prob = reader.parse_problem("task1_sokoban/ai/domain_b.pddl", str(pfile))
            with OneshotPlanner(name="fast-downward-opt") as planner:
                res = planner.solve(prob, timeout=15.0)
                if res.plan is None:
                    return None
                return [str(a) for a in res.plan.actions]

    def run(self, max_replans: int = 5, video_path: Path | None = None) -> dict:
        r_cell = self.inst.robot
        r_dir = self.inst.facing
        active_boxes = {f"b{i+1}": pos for i, pos in enumerate(self.inst.boxes)}

        replans = 0
        actions_exec = 0
        aborted = False

        while not aborted:
            # Controllo goal raggiunto
            if self.inst.scenario in (1, 3) and set(active_boxes.values()) == set(self.inst.targets):
                print("GOAL RAGGIUNTO!", flush=True)
                success = True
                break

            plan_strs = self.plan(r_cell, r_dir, list(active_boxes.values()))
            if plan_strs is None:
                print("NESSUN PIANO ESISTE dallo stato corrente. Stop.", flush=True)
                success = False
                break

            print(f"Piano trovato ({len(plan_strs)} azioni): {plan_strs[:4]}...", flush=True)

            replan_needed = False
            for act_str in plan_strs:
                actions_exec += 1
                name, args_raw = act_str.split("(")
                args = [x.strip() for x in args_raw.rstrip(")").split(",")]

                if name in ("turn_left_90", "turn_right_90"):
                    expected_dir = args[1]
                    expected_r = r_cell
                    expected_boxes = dict(active_boxes)
                    self.exec_turn(expected_dir)

                elif name == "f-move":
                    to_cell_str, d_str = args[1], args[2]
                    rr, cc = map(int, to_cell_str[1:].split("_"))
                    expected_r = (rr - 1, cc - 1)
                    expected_dir = d_str
                    expected_boxes = dict(active_boxes)
                    self.exec_drive(expected_r, expected_dir)

                elif name in ("f-push", "f-push-to-sink"):
                    box_cell_str, after_str, bname, d_str = args[1], args[2], args[3], args[4]
                    br, bc = map(int, box_cell_str[1:].split("_"))
                    ar, ac = map(int, after_str[1:].split("_"))
                    b_cell = (br - 1, bc - 1)
                    a_cell = (ar - 1, ac - 1)
                    expected_r = b_cell
                    expected_dir = d_str
                    expected_boxes = dict(active_boxes)
                    expected_boxes[bname] = a_cell
                    self.exec_push(bname, b_cell, a_cell, d_str)
                else:
                    raise ValueError(f"Azione sconosciuta: {act_str}")

                # Ricostruzione stato simbolico dal simulatore
                obs_r, obs_dir, obs_boxes = self.read_symbolic_state(active_boxes)
                r_cell, r_dir, active_boxes = obs_r, obs_dir, obs_boxes

                if (obs_r != expected_r) or (obs_dir != expected_dir) or (obs_boxes != expected_boxes):
                    replans += 1
                    print(
                        f"  [REPLAN #{replans}] Atteso robot={expected_r},{expected_dir} boxes={expected_boxes} | "
                        f"Osservato robot={obs_r},{obs_dir} boxes={obs_boxes}",
                        flush=True,
                    )
                    replan_needed = True
                    if replans > max_replans:
                        print("Superato max_replans. Stop.", flush=True)
                        success = False
                        aborted = True
                        break
                    break

            if not replan_needed and not (
                self.inst.scenario in (1, 3) and set(active_boxes.values()) == set(self.inst.targets)
            ):
                if replans > max_replans:
                    success = False
                    break

        if self.renderer is not None:
            self.renderer.close()
            if video_path and self.frames:
                save_mp4(self.frames, video_path, fps=25)
                print(f"Video salvato in {video_path}", flush=True)

        return {"success": success, "actions_executed": actions_exec, "replans": replans}


def main() -> None:
    ckpt = torch.load("task1_sokoban/ml/best_push_mlp.pt", map_location="cpu", weights_only=True)
    mlp = PushMLP(ckpt["in_dim"], ckpt["hidden_dims"], ckpt["out_dim"], ckpt["activation"])
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    with open("task1_sokoban/ml/push_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # Test 1: Istanza 5x5 Scenario 3 con masse e attriti variati (sconosciuti al planner)
    inst = generate_instance(map_size=5, scenario=3, num_boxes=2, seed=1)
    print("=== Esecuzione Executive 5x5 Scenario 3 (seed=1) ===")
    exe = SokobanExecutive(
        inst,
        box_masses=[0.85, 1.65],
        box_frictions=[0.15, 0.26],
        mlp=mlp,
        scaler=scaler,
        record_video=True,
    )
    res1 = exe.run(video_path=Path("task1_sokoban/results/videos/task1_executive_full.mp4"))
    print("Esito Test 1:", res1)

    # Test 2: Dimostrazione replanning con cassa bloccata (massa estrema 25 kg)
    inst2 = generate_instance(map_size=5, scenario=1, num_boxes=1, seed=2)
    print("\n=== Test Replanning con cassa troppo pesante (25 kg) ===")
    exe2 = SokobanExecutive(
        inst2,
        box_masses=[25.0],
        box_frictions=[0.95],
        mlp=mlp,
        scaler=scaler,
        record_video=False,
    )
    res2 = exe2.run(max_replans=2)
    print("Esito Test 2 (atteso fallimento spinta + replan + stop):", res2)


if __name__ == "__main__":
    main()
