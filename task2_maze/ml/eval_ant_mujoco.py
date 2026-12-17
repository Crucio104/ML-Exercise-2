"""
Valutazione in MuJoCo della policy di camminata dell'Ant (Task 2 - ML).
Testa lo spostamento di 1 cella (0.75 m) nelle 4 direzioni cardinali (N, S, E, W)
e salva il video dimostrativo in task2_maze/results/videos/ant_walk_4dirs.mp4.
"""

import pickle
from pathlib import Path

import mujoco
import numpy as np
import torch

from task1_sokoban.ml.eval_push_mujoco import save_mp4
from task2_maze.ml.train_ant_policy import AntMLP

TORSO_R = 0.05
LEG_L = 0.04
LEG_R = 0.02


def build_ant_mjcf(extra_worldbody: str = "", floor_size: float = 12.0, start_pos=(0.0, 0.0)) -> str:
    z0 = LEG_L * 2 + LEG_R
    return f"""
<mujoco model="ant_maze">
    <compiler autolimits="true"/>
    <option integrator="implicitfast" timestep="0.01"/>
    <asset>
      <texture name="grid" type="2d" builtin="checker" rgb1="0.28 0.30 0.38" rgb2="0.36 0.38 0.48"
        width="300" height="300" mark="edge" markrgb=".9 .9 .9"/>
      <material name="grid_mat" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>
    <worldbody>
        <light diffuse=".6 .6 .6" pos="0 0 5" dir="0 0 -1"/>
        <geom name="floor" type="plane" size="{floor_size} {floor_size} 0.1"
              material="grid_mat" condim="3" friction="1.0 0.001 0.001"/>
        {extra_worldbody}
        <body name="ant" pos="{start_pos[0]:.3f} {start_pos[1]:.3f} {z0:.4f}" euler="0 0 0">
            <geom name="ant_geom" pos="0 0 0" size="{TORSO_R}" type="sphere" rgba="1 0 0 1" density="1500"/>
            <geom name="eye1_geom" pos="{TORSO_R*7/8} 0.02 {TORSO_R/2}" size="{TORSO_R/4}" type="sphere" rgba="0 0 0 1" mass="0.000001"/>
            <geom name="eye2_geom" pos="{TORSO_R*7/8} -0.02 {TORSO_R/2}" size="{TORSO_R/4}" type="sphere" rgba="0 0 0 1" mass="0.000001"/>
            <joint armature="0" damping="0" limited="false" margin="0.01" name="ant_freejoint" pos="0 0 0" type="free"/>

          <body name="front_left_leg" pos="0 0 0">
            <geom fromto="0 0 0 {LEG_L} {LEG_L} 0" name="aux_1_geom" size="{LEG_R}" type="capsule"/>
            <body name="aux_1" pos="{LEG_L} {LEG_L} 0">
              <joint axis="0 0 1" name="hip_fl" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
              <geom fromto="0 0 0 {LEG_L} {LEG_L} 0" name="fl_leg_geom" size="{LEG_R}" type="capsule"/>
              <body pos="{LEG_L} {LEG_L} 0">
                <joint axis="1 -1 0" name="ankle_fl" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                <geom pos="0 0 {-LEG_L}" name="fl_ankle_geom" size="{LEG_R} {LEG_L}" type="capsule"/>
                <geom pos="0 0 {-2*LEG_L-0.001}" name="fl_tip" size="{LEG_R}" type="sphere" rgba="0 0 0 1"/>
              </body>
            </body>
          </body>
          <body name="front_right_leg" pos="0 0 0">
            <geom fromto="0 0 0 {LEG_L} {-LEG_L} 0" name="aux_2_geom" size="{LEG_R}" type="capsule"/>
            <body name="aux_2" pos="{LEG_L} {-LEG_L} 0">
              <joint axis="0 0 1" name="hip_fr" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
              <geom fromto="0 0 0 {LEG_L} {-LEG_L} 0" name="fr_leg_geom" size="{LEG_R}" type="capsule"/>
              <body pos="{LEG_L} {-LEG_L} 0">
                <joint axis="-1 -1 0" name="ankle_fr" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                <geom pos="0 0 {-LEG_L}" name="fr_ankle_geom" size="{LEG_R} {LEG_L}" type="capsule"/>
                <geom pos="0 0 {-2*LEG_L-0.001}" name="fr_tip" size="{LEG_R}" type="sphere" rgba="0 0 0 1"/>
              </body>
            </body>
          </body>
          <body name="back_left_leg" pos="0 0 0">
            <geom fromto="0 0 0 {-LEG_L} {LEG_L} 0" name="aux_3_geom" size="{LEG_R}" type="capsule"/>
            <body name="aux_3" pos="{-LEG_L} {LEG_L} 0">
              <joint axis="0 0 1" name="hip_bl" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
              <geom fromto="0 0 0 {-LEG_L} {LEG_L} 0" name="bl_leg_geom" size="{LEG_R}" type="capsule"/>
              <body pos="{-LEG_L} {LEG_L} 0">
                <joint axis="1 1 0" name="ankle_bl" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                <geom pos="0 0 {-LEG_L}" name="bl_ankle_geom" size="{LEG_R} {LEG_L}" type="capsule"/>
                <geom pos="0 0 {-2*LEG_L-0.001}" name="bl_tip" size="{LEG_R}" type="sphere" rgba="0 0 0 1"/>
              </body>
            </body>
          </body>
          <body name="back_right_leg" pos="0 0 0">
            <geom fromto="0 0 0 {-LEG_L} {-LEG_L} 0" name="aux_4_geom" size="{LEG_R}" type="capsule"/>
            <body name="aux_4" pos="{-LEG_L} {-LEG_L} 0">
              <joint axis="0 0 1" name="hip_br" pos="0 0 0" limited="true" range="-30 30" type="hinge"/>
              <geom fromto="0 0 0 {-LEG_L} {-LEG_L} 0" name="br_leg_geom" size="{LEG_R}" type="capsule"/>
              <body pos="{-LEG_L} {-LEG_L} 0">
                <joint axis="-1 1 0" name="ankle_br" pos="0 0 0" limited="true" range="0 60" type="hinge"/>
                <geom pos="0 0 {-LEG_L}" name="br_ankle_geom" size="{LEG_R} {LEG_L}" type="capsule"/>
                <geom pos="0 0 {-2*LEG_L-0.001}" name="br_tip" size="{LEG_R}" type="sphere" rgba="0 0 0 1"/>
              </body>
            </body>
          </body>
        </body>
    </worldbody>
    <actuator>
      <motor name="eff0" joint="hip_fl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
      <motor name="eff1" joint="ankle_fl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
      <motor name="eff2" joint="hip_fr" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
      <motor name="eff3" joint="ankle_fr" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
      <motor name="eff4" joint="hip_bl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
      <motor name="eff5" joint="ankle_bl" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
      <motor name="eff6" joint="hip_br" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
      <motor name="eff7" joint="ankle_br" ctrllimited="true" ctrlrange="-1 1" gear="1"/>
    </actuator>
</mujoco>
"""


def encode_ant_state(model, data, target_xy: np.ndarray) -> np.ndarray:
    torso = data.body("ant")
    torso_pos = torso.xpos[:2]
    torso_rot = torso.xmat.reshape(3, 3)
    torso_yaw = float(np.arctan2(torso_rot[1, 0], torso_rot[0, 0]))
    torso_vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, torso.id, torso_vel, 1)
    joint_pos = data.qpos[7:15]
    joint_vel = data.qvel[6:14]

    to_target = target_xy - torso_pos
    target_dist = float(np.linalg.norm(to_target))
    target_angle = float(np.arctan2(to_target[1], to_target[0])) - torso_yaw
    up = torso_rot[2, :]
    vel = torso_vel[3:]
    ang_vel = torso_vel[:3]

    return np.concatenate([
        [target_dist, np.cos(target_angle), np.sin(target_angle)],
        up,
        vel,
        ang_vel,
        joint_pos,
        joint_vel,
    ]).astype(np.float32)


def main() -> None:
    ckpt = torch.load("task2_maze/ml/best_ant_mlp.pt", map_location="cpu", weights_only=True)
    mlp = AntMLP(ckpt["in_dim"], ckpt["hidden_dims"], ckpt["out_dim"], ckpt["activation"])
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    with open("task2_maze/ml/ant_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    # Test: cammina di 0.75 m verso Nord (+y), Est (+x), Sud (-y), Ovest (-x) in sequenza
    waypoints = [
        ("East", np.array([0.75, 0.0])),
        ("North", np.array([0.75, 0.75])),
        ("West", np.array([0.0, 0.75])),
        ("South", np.array([0.0, 0.0])),
    ]
    markers = "".join(
        f'<geom type="cylinder" pos="{wp[0]:.2f} {wp[1]:.2f} 0.01" size="0.10 0.01" contype="0" conaffinity="0" rgba="0.2 0.85 0.2 0.6"/>'
        for _, wp in waypoints
    )
    mjcf = build_ant_mjcf(extra_worldbody=markers)
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)
    data.qpos[7:15] = [0.03, 0.15, -0.02, 0.15, 0.02, 0.15, -0.03, 0.15]
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.375, 0.375, 0.0]
    camera.distance = 2.2
    camera.azimuth = 90
    camera.elevation = -60

    frames = []
    fps = 25
    frame_skip = int(round(1.0 / fps / model.opt.timestep))  # 4 steps = 0.04s
    rng = np.random.default_rng(42)

    for dir_name, wp in waypoints:
        for step in range(250):  # max 10.0s per passo da 0.75 m (come Colab2)
            obs = encode_ant_state(model, data, wp)
            if obs[0] < 0.08:
                break
            obs_s = scaler.transform(obs.reshape(1, -1))
            with torch.no_grad():
                ctrl = mlp(torch.from_numpy(obs_s).float()).numpy()[0]
            if np.linalg.norm(obs[6:8]) < 0.04 and step > 5:
                ctrl = ctrl + rng.normal(0, 0.12, size=8)
            data.ctrl[:] = np.clip(ctrl, -1.0, 1.0)
            mujoco.mj_step(model, data, frame_skip)
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render())
        pos = data.body("ant").xpos[:2]
        err = float(np.linalg.norm(pos - wp))
        print(f"Step {dir_name:5s} -> target={wp}, reached={np.round(pos, 3)}, err={err:.4f} m", flush=True)

    renderer.close()
    vid_dir = Path("task2_maze/results/videos")
    vid_dir.mkdir(parents=True, exist_ok=True)
    vpath = vid_dir / "ant_walk_4dirs.mp4"
    save_mp4(frames, vpath, fps=fps)
    print(f"Video salvato in {vpath}")


if __name__ == "__main__":
    main()
