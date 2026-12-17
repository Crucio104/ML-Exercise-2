"""
Valutazione in simulazione MuJoCo della policy di spinta appresa (Task 1 - ML).
Usa lo stesso modello MJCF e lo stesso state encoder di MLHW2_2026_diffdrive.ipynb.
Salva le metriche e alcuni video MP4 dimostrativi in task1_sokoban/results/videos/.
"""

import pickle
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch

from task1_sokoban.ml.train_push_policy import PushMLP

WHEEL_BASE = 0.34
WHEEL_RADIUS = 0.1

MJCF_XML = f"""
<mujoco model="diff_drive">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>

    <asset>
      <texture name="grid" type="2d" builtin="checker" rgb1="0.3 0.3 0.4" rgb2="0.4 0.4 0.6"
        width="300" height="300" mark="edge" markrgb=".9 .9 .9"/>
      <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>

    <worldbody>
        <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="10 10 0.1"
              material="grid_mat" condim="3"
              friction="1.0 0.001 0.001" />

        <body name="diffdrive" pos="0 0 0.1">
            <joint type="free" name="root"/>
            <geom type="box" pos="-0.1 0 0" size="0.2 {WHEEL_BASE/2-0.02-0.01} 0.05" rgba="0 0.9 0 1" density="1000"/>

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

        <body name="box1" pos="0 1.0 0.15">
            <freejoint name="box1_freejoint"/>
            <geom name="box1" type="box" size="0.15 0.15 0.15" mass="1.0" priority="1"
                  friction="0.2 0.001 0.001" rgba="0.75 0.5 0.25 1"/>
        </body>
    </worldbody>

    <contact>
        <exclude body1="left_wheel" body2="box1"/>
        <exclude body1="right_wheel" body2="box1"/>
    </contact>

    <actuator>
        <velocity joint="left_wheel_joint" ctrlrange="-5 5" kv="1.0" name="left_velocity_actuator"/>
        <velocity joint="right_wheel_joint" ctrlrange="-5 5" kv="1.0" name="right_velocity_actuator"/>
    </actuator>
</mujoco>
"""


def yaw_from_rotation(xmat: np.ndarray) -> float:
    rot = xmat.reshape(3, 3)
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def encode_push_state(model, data, target_xy: np.ndarray, box_name: str = "box1") -> np.ndarray:
    robot_xy = data.body("diffdrive").xpos[:2]
    robot_yaw = yaw_from_rotation(data.body("diffdrive").xmat)
    box_xy = data.body(box_name).xpos[:2]
    box_mass = model.body(box_name).mass[0]
    box_friction = model.geom(box_name).friction[0]

    robot_box = box_xy - robot_xy
    box_target = target_xy - box_xy
    robot_box_dist = float(np.linalg.norm(robot_box))
    box_target_dist = float(np.linalg.norm(box_target))
    robot_box_heading = wrap_angle(np.arctan2(robot_box[1], robot_box[0]) - robot_yaw)
    box_target_heading = wrap_angle(np.arctan2(box_target[1], box_target[0]) - robot_yaw)

    return np.array(
        [robot_box_dist, robot_box_heading, box_target_dist, box_target_heading, box_mass, box_friction],
        dtype=np.float32,
    )


def make_push_scene(box_mass: float, box_friction: float, box_pos: np.ndarray, box_yaw: float, target_pos: np.ndarray):
    scene_xml = MJCF_XML.replace(
        "</worldbody>",
        f"""
        <geom name="target1" type="box" pos="{target_pos[0]} {target_pos[1]} 0.15" size="0.15 0.15 0.15"
              contype="0" conaffinity="0" rgba="0.3 0.8 0.3 0.35"/>
    </worldbody>""",
    )
    model = mujoco.MjModel.from_xml_string(scene_xml)
    box = model.body("box1")
    box.inertia[:] *= box_mass / box.mass[0]
    box.mass[0] = box_mass
    model.geom("box1").friction[0] = box_friction

    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)

    box_adr = model.joint("box1_freejoint").qposadr[0]
    data.qpos[box_adr : box_adr + 7] = [
        box_pos[0],
        box_pos[1],
        0.15,
        np.cos(box_yaw / 2),
        0,
        0,
        np.sin(box_yaw / 2),
    ]
    mujoco.mj_forward(model, data)
    return model, data


def save_mp4(frames: list[np.ndarray], path: Path, fps: int = 25) -> None:
    h, w, _ = frames[0].shape
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def run_episode(mlp, scaler, box_mass: float, box_friction: float, box_offset: float = 0.0,
                box_yaw: float = 0.0, duration: float = 6.0, video_path: Path | None = None) -> dict:
    box_pos = np.array([0.26, box_offset])
    target_pos = np.array([0.86, 0.0])
    model, data = make_push_scene(box_mass, box_friction, box_pos, box_yaw, target_pos)

    fps = 25
    frame_skip = int(round(1.0 / fps / model.opt.timestep))  # 4 steps = 0.04s
    renderer = mujoco.Renderer(model, height=480, width=640) if video_path else None
    if renderer is not None:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.5, 0.0, 0.0]
        camera.distance = 2.5
        camera.azimuth = 0
        camera.elevation = -45

    frames = []
    for _ in range(int(duration * fps)):
        obs = encode_push_state(model, data, target_pos, box_name="box1")
        obs_scaled = scaler.transform(obs.reshape(1, -1))
        with torch.no_grad():
            ctrl = mlp(torch.from_numpy(obs_scaled).float()).numpy()[0]
        data.ctrl[:] = np.clip(ctrl, -5.0, 5.0)
        mujoco.mj_step(model, data, frame_skip)
        if renderer is not None:
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        save_mp4(frames, video_path, fps=fps)

    box_xy = data.body("box1").xpos[:2]
    err = float(np.linalg.norm(box_xy - target_pos))
    final_yaw = np.degrees(yaw_from_rotation(data.body("box1").xmat))
    return {
        "mass": box_mass,
        "friction": box_friction,
        "offset": box_offset,
        "init_yaw": np.degrees(box_yaw),
        "final_err_m": err,
        "final_yaw_deg": final_yaw,
        "success": err < 0.08,
    }


def main() -> None:
    ckpt = torch.load("task1_sokoban/ml/best_push_mlp.pt", map_location="cpu", weights_only=True)
    mlp = PushMLP(ckpt["in_dim"], ckpt["hidden_dims"], ckpt["out_dim"], ckpt["activation"])
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    with open("task1_sokoban/ml/push_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    vid_dir = Path("task1_sokoban/results/videos")
    vid_dir.mkdir(parents=True, exist_ok=True)

    test_cases = [
        (0.60, 0.12, 0.00, 0.00, vid_dir / "push_light_lowfric.mp4"),
        (1.00, 0.20, 0.00, 0.00, None),
        (1.36, 0.23, 0.05, 0.34, vid_dir / "push_misaligned_colab_ex.mp4"),
        (1.80, 0.28, -0.04, -0.25, vid_dir / "push_heavy_highfric.mp4"),
        (0.80, 0.25, 0.06, 0.20, None),
        (1.50, 0.15, -0.05, 0.15, None),
        (1.95, 0.30, 0.00, 0.00, None),
        (0.55, 0.29, 0.03, -0.30, None),
    ]

    results = []
    for mass, fric, off, yaw, vpath in test_cases:
        res = run_episode(mlp, scaler, mass, fric, off, yaw, duration=6.0, video_path=vpath)
        results.append(res)
        print(
            f"mass={mass:.2f} kg | fric={fric:.2f} | off={off:+.2f} m | init_yaw={res['init_yaw']:+5.1f} deg "
            f"-> err={res['final_err_m']:.4f} m | final_yaw={res['final_yaw_deg']:+5.1f} deg | success={res['success']}",
            flush=True,
        )

    n_succ = sum(r["success"] for r in results)
    mean_err = np.mean([r["final_err_m"] for r in results])
    print(f"\nTotale successi (err < 0.08 m): {n_succ}/{len(results)} | Errore medio finale: {mean_err:.4f} m")


if __name__ == "__main__":
    main()
