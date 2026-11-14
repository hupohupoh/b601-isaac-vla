"""Replay demonstration trajectory from dataset on B601-DM MuJoCo simulation."""
import os
from pathlib import Path
import cv2
import mujoco
import numpy as np
import pandas as pd

SCENE_XML = Path("D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/assets/b601_dm/mjcf/scene_task1.xml")
DATASET_PARQUET = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/data/chunk-000/file-000.parquet")
OUTPUT_DIR = Path("D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/reports/replay_ep0")


def motor_to_finger(theta_motor: float) -> float:
    """Map motor angle (rad, [-4.712, 0]) to finger displacement (m, [0, 0.05]).
    0.0 rad -> fully closed (0.0m)
    -4.712 rad -> fully open (0.05m)
    """
    clamped_theta = np.clip(theta_motor, -4.712, 0.0)
    return float(0.05 * (abs(clamped_theta) / 4.712))


def finger_to_motor(d_finger: float) -> float:
    """Map finger displacement (m, [0, 0.05]) back to motor angle (rad, [-4.712, 0])."""
    clamped_d = np.clip(d_finger, 0.0, 0.05)
    return float(-4.712 * (clamped_d / 0.05))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Model and Data
    print(f"Loading scene from {SCENE_XML}...")
    m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    d = mujoco.MjData(m)

    renderer = mujoco.Renderer(m, height=480, width=640)

    # 2. Load Episode 0 trajectory
    print(f"Loading Episode 0 from {DATASET_PARQUET}...")
    df = pd.read_parquet(DATASET_PARQUET)
    ep0 = df[df["episode_index"] == 0].reset_index(drop=True)
    n_frames = len(ep0)
    print(f"Episode 0 has {n_frames} frames @ 30Hz.")

    # 3. Reset and set initial robot joint positions to frame 0 state
    init_state = ep0.iloc[0]["observation.state"]
    # Joint addresses in qpos:
    # purple_box_joint (freejoint): qposadr = 0 (7 elements: x,y,z, qw,qx,qy,qz)
    # joint1 to joint6: qposadr = 7 to 12
    # finger_left: qposadr = 13
    # finger_right: qposadr = 14
    d.qpos[7:13] = init_state[:6]
    init_finger = motor_to_finger(init_state[6])
    d.qpos[13] = init_finger
    d.qpos[14] = -init_finger

    # Initial control
    d.ctrl[:6] = init_state[:6]
    d.ctrl[6] = init_finger

    mujoco.mj_forward(m, d)

    box_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "purple_box")
    plate_site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "plate_center")
    plate_pos = d.site_xpos[plate_site_id].copy()

    # Setup video writers
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ext_writer = cv2.VideoWriter(str(OUTPUT_DIR / "replay_ep0_external.mp4"), fourcc, 30.0, (640, 480))
    wrist_writer = cv2.VideoWriter(str(OUTPUT_DIR / "replay_ep0_wrist.mp4"), fourcc, 30.0, (640, 480))

    substeps = int(round(1.0 / (30.0 * m.opt.timestep)))  # e.g. 17 substeps
    print(f"Simulating @ 30Hz with {substeps} physics substeps per control step (dt={m.opt.timestep}s)...")

    box_z_history = []
    box_pos_history = []
    contact_history = []

    for frame_idx in range(n_frames):
        # Target action for this frame
        action = ep0.iloc[frame_idx]["action"]
        target_joints = action[:6]
        target_finger = motor_to_finger(action[6])

        # Apply control
        d.ctrl[:6] = target_joints
        d.ctrl[6] = target_finger

        # Step physics for 1 control period (33.3ms)
        for _ in range(substeps):
            d.qfrc_applied[6:12] = d.qfrc_bias[6:12]
            mujoco.mj_step(m, d)

        # Track purple box state
        box_pos = d.xpos[box_body_id].copy()
        box_z_history.append(box_pos[2])
        box_pos_history.append(box_pos)

        # Render cameras every 2 frames for video (or every frame)
        renderer.update_scene(d, camera="external")
        img_ext = renderer.render()
        ext_writer.write(cv2.cvtColor(img_ext, cv2.COLOR_RGB2BGR))

        renderer.update_scene(d, camera="wrist")
        img_wri = renderer.render()
        wrist_writer.write(cv2.cvtColor(img_wri, cv2.COLOR_RGB2BGR))

        # Check contact between fingers and box
        has_contact = False
        for c_idx in range(d.ncon):
            con = d.contact[c_idx]
            b1 = m.geom_bodyid[con.geom1]
            b2 = m.geom_bodyid[con.geom2]
            if (b1 == box_body_id or b2 == box_body_id):
                has_contact = True
                break
        contact_history.append(has_contact)

        if frame_idx % 50 == 0 or frame_idx == n_frames - 1:
            t = ep0.iloc[frame_idx]["timestamp"]
            print(f"Frame {frame_idx:3d}/{n_frames} (t={t:.2f}s): Box Z = {box_pos[2]:.4f} m, Contact={has_contact}")

    ext_writer.release()
    wrist_writer.release()

    box_z_history = np.array(box_z_history)
    box_pos_history = np.array(box_pos_history)

    init_z = box_z_history[0]
    max_z = box_z_history.max()
    final_pos = box_pos_history[-1]

    lift_height = max_z - init_z
    dist_to_plate = np.linalg.norm(final_pos[:2] - plate_pos[:2])

    print("\n=== Replay Quantitative Evaluation ===")
    print(f"Initial Box Pos: {np.round(box_pos_history[0], 4)}")
    print(f"Final Box Pos:   {np.round(final_pos, 4)}")
    print(f"Plate Pos:       {np.round(plate_pos, 4)}")
    print(f"Max Box Lift:    {lift_height * 100:.2f} cm (threshold > 3.0 cm)")
    print(f"Distance to Plate Center: {dist_to_plate * 100:.2f} cm (plate radius = 9.5 cm)")

    lift_success = lift_height > 0.03
    place_success = dist_to_plate < 0.095 and final_pos[2] < 0.09

    print(f"Lift Success:  {lift_success}")
    print(f"Place Success: {place_success}")
    print(f"Overall Task Success: {lift_success and place_success}")
    print(f"Videos saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
