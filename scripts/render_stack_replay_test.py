import cv2
import mujoco
import numpy as np
import pandas as pd
from pathlib import Path

# Load scene
xml_path = "D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/assets/b601_dm/mjcf/scene_task1.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

renderer = mujoco.Renderer(model, height=480, width=640)

DATA_DIR = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/data")
target_file = DATA_DIR / "chunk-000" / "file-003.parquet"
df = pd.read_parquet(target_file)
ep_df = df[df["episode_index"] == 185].sort_values("frame_index")

out_dir = Path("D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/reports/stack_test_render")
out_dir.mkdir(parents=True, exist_ok=True)

j_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")] for i in range(1, 7)]

# Render a few frames: 0, 50, 150, 200, 250, 300, 350, 540
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "external_cam")
wrist_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")

for f in [0, 50, 150, 200, 250, 300, 350, 540]:
    row = ep_df[ep_df["frame_index"] == f]
    if len(row) > 0:
        s = row["observation.state"].iloc[0]
        for idx, adr in enumerate(j_adr):
            data.qpos[adr] = s[idx]
        # gripper: s[6] is negative when open (~ -5.4), 0 when closed
        # finger displacement: 0.05 * (1 - |theta| / 4.712)
        # when theta = -5.4, clamped to 0 opening displacement
        disp = 0.05 * min(1.0, max(0.0, 1.0 - abs(s[6]) / 4.712))
        data.qpos[13] = disp
        data.qpos[14] = -disp

        mujoco.mj_forward(model, data)

        renderer.update_scene(data, camera=cam_id)
        img_ext = renderer.render()
        cv2.imwrite(str(out_dir / f"sim_ext_{f:03d}.jpg"), cv2.cvtColor(img_ext, cv2.COLOR_RGB2BGR))

        renderer.update_scene(data, camera=wrist_cam_id)
        img_wrist = renderer.render()
        cv2.imwrite(str(out_dir / f"sim_wrist_{f:03d}.jpg"), cv2.cvtColor(img_wrist, cv2.COLOR_RGB2BGR))
        print(f"Rendered frame {f}")

print("Done rendering test frames.")
