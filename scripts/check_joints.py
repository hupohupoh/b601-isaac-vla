import mujoco

xml_path = "D:/sirui_pj/b601_isaac_vla/worktrees/dataset30hz/assets/b601_dm/mjcf/scene_task1.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
print("nq =", model.nq)
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    qpos_adr = model.jnt_qposadr[i]
    print(f"Joint {i}: name={name}, qposadr={qpos_adr}")
