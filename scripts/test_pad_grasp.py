"""Test realistic Damiao motor rate-limited replay for B601-DM task 1."""
from pathlib import Path
import mujoco
import numpy as np
import pandas as pd

SCENE_XML = Path("D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/assets/b601_dm/mjcf/scene_task1.xml")
DATASET_PARQUET = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/data/chunk-000/file-000.parquet")

def main():
    df = pd.read_parquet(DATASET_PARQUET)
    ep0 = df[df["episode_index"] == 0].reset_index(drop=True)

    with open(SCENE_XML, "r", encoding="utf-8") as f:
        text = f.read()

    # Desk at z = 0.035
    text = text.replace(
        'name="desk_surface" type="plane" size="1.2 1.2 0.02" pos="0.35 0 0.05"',
        'name="desk_surface" type="plane" size="1.2 1.2 0.02" pos="0.35 0 0.035"',
    )

    # Plate at z = 0.037
    text = text.replace(
        'name="white_plate" pos="0.55 0.24 0.052"',
        'name="white_plate" pos="0.53 0.20 0.037"',
    )

    # Gripper actuator with realistic Damiao motor properties: kp=2500, kv=80, forcerange=[-60, 60]
    text = text.replace(
        'name="gripper_actuator" joint="finger_left" kp="3000" kv="100" forcerange="-200 200"',
        'name="gripper_actuator" joint="finger_left" kp="2500" kv="80" forcerange="-60 60"',
    )

    tmp_xml = SCENE_XML.parent / "scene_task1_tmp.xml"
    tmp_xml.write_text(text, encoding="utf-8")

    m = mujoco.MjModel.from_xml_path(str(tmp_xml))
    d = mujoco.MjData(m)

    box_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "purple_box")
    plate_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "plate_center")

    d.qpos[0:3] = [0.449, 0.004, 0.070]
    d.qpos[3:7] = [1, 0, 0, 0]

    init_state = ep0.iloc[0]["observation.state"]
    d.qpos[7:13] = init_state[:6]
    d.qpos[13] = 0.05 * (abs(init_state[6]) / 4.712)
    d.qpos[14] = -d.qpos[13]
    d.ctrl[6] = d.qpos[13]
    mujoco.mj_forward(m, d)

    dt_ctrl = 1.0 / 30.0
    substeps = int(round(dt_ctrl / m.opt.timestep))

    # Damiao motor speed limit: 0.026 m/s
    max_vel_finger = 0.026
    filtered_finger_ctrl = d.qpos[13]

    max_z = 0.070
    for f in range(270):
        curr_state = ep0.iloc[f]["observation.state"]
        next_state = ep0.iloc[min(f + 1, len(ep0) - 1)]["observation.state"]
        v_joints = (next_state[:6] - curr_state[:6]) / dt_ctrl

        act_grip = ep0.iloc[f]["action"][6]
        raw_target_finger = 0.05 * (abs(act_grip) / 4.712)
        delta = raw_target_finger - filtered_finger_ctrl
        max_step = max_vel_finger * dt_ctrl
        filtered_finger_ctrl += np.clip(delta, -max_step, max_step)
        d.ctrl[6] = filtered_finger_ctrl

        for s in range(substeps):
            frac = (s + 1) / substeps
            d.qpos[7:13] = curr_state[:6] + frac * (next_state[:6] - curr_state[:6])
            d.qvel[6:12] = v_joints
            mujoco.mj_step(m, d)

        z = d.xpos[box_id][2]
        if z > max_z:
            max_z = z
        if f in [170, 180, 190, 200, 210, 220, 230, 240, 250, 260]:
            print(f"F{f:03d}: BoxPos={np.round(d.xpos[box_id], 4)}, FingerQpos={d.qpos[13]*1000:.1f}mm, Target={filtered_finger_ctrl*1000:.1f}mm")

    final_pos = d.xpos[box_id].copy()
    plate_pos = d.site_xpos[plate_id].copy()
    dist = np.linalg.norm(final_pos[:2] - plate_pos[:2])
    lift = max_z - 0.070
    print(f"\nResult: MaxZ={max_z:.4f}m, Lift={lift*100:.1f}cm, DistToPlate={dist*100:.1f}cm, FinalPos={np.round(final_pos, 3)}")

if __name__ == "__main__":
    main()
