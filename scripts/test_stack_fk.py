import mujoco
import numpy as np
import pandas as pd
from pathlib import Path

xml_path = "D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/assets/b601_dm/mjcf/scene_task1.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

DATA_DIR = Path("D:/B601_full_datasets_20261113/final/b601_dataset_v1/dataset/data")
target_file = DATA_DIR / "chunk-000" / "file-003.parquet"
df = pd.read_parquet(target_file)
ep_df = df[df["episode_index"] == 185].sort_values("frame_index")

end_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "end_link")
print(f"end_link body id: {end_body_id}")

j_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")] for i in range(1, 7)]
print("Joint 1..6 qpos addresses:", j_adr)

for f in [0, 50, 150, 200, 250, 300, 350, 540]:
    row = ep_df[ep_df["frame_index"] == f]
    if len(row) > 0:
        s = row["observation.state"].iloc[0]
        for idx, adr in enumerate(j_adr):
            data.qpos[adr] = s[idx]
        mujoco.mj_forward(model, data)
        tcp_pos = data.xpos[end_body_id].copy()
        print(f"Frame {f:3d} (direct): TCP pos = [{tcp_pos[0]:.4f}, {tcp_pos[1]:.4f}, {tcp_pos[2]:.4f}]")
