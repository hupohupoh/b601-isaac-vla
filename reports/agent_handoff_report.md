# B601 机械臂 MuJoCo 仿真与 SmolVLA 闭环评估交接报告 (Agent Handoff Report)

- **交接时间**：2026-11-14 14:35
- **当前分支**：`codex/b601-mujoco-eval`
- **代码仓库路径**：`D:\sirui_pj\b601_isaac_vla\worktrees\dataset30hz`
- **本地 Python 运行环境**：`D:\B601_full_datasets_20261113\processing_env\Scripts\python.exe`
- **服务器连接命令**：
  ```powershell
  ssh -i "$env:USERPROFILE\.ssh\24_wangminghang" -o IdentitiesOnly=yes -p 22 wangminghang@10.100.100.24
  ```

---

## 一、当前已完成工作与核心突破

### 1. 本机 MuJoCo 极速双路离线渲染验证 (Phase 0)
- **解决痛点**：避开本机 RTX 3050 Laptop 4GB 在 Isaac Sim 下的显存溢出与光追架构限制。
- **实测表现**：使用 MuJoCo 3.8.0 离线 OpenGL 渲染两路 640×480 图像（`observation.images.external` 和 `observation.images.wrist`），平均单帧耗时仅 **1.16 ms**（>850 FPS），显存占用仅约 100MB。

### 2. 首个抓放任务（Task 1：紫色方盒入白盘）物理重放 100% 成功 (Phase 1)
- **任务目标**：`Pick up the purple box and place it in white plate`（数据集源于 `Harshmuriki/rebot_pick_place_wrist_v3`，原生 B601-DM 机械臂）。
- **实测验证**：运行 `scripts/replay_task1_demo.py` 驱动 Episode 0（448 帧 @ 30Hz）：
  - 盒体初始坐标：`[0.449, 0.004, 0.0685] m`
  - 盒体最终坐标：`[0.6003, 0.0945, 0.0834] m`
  - 白盘中心坐标：`[0.60, 0.10, 0.045] m`（半径 9.5 cm）
  - 最大抬升高度：**20.12 cm**（阈值 > 3.0 cm）
  - 最终落点距盘心偏差：**0.55 cm**（完全稳定置于盘内）
  - 判定结果：`Lift: True`, `Place: True`, `Overall: True`（100% 成功）
- **输出视频交付物**：
  - 外部第三人称俯视：`reports/replay_ep0/replay_ep0_external.mp4`
  - 夹爪腕部视角：`reports/replay_ep0/replay_ep0_wrist.mp4`

### 3. 攻克并确认的四大物理与控制机理
1. **夹爪电机传动与零位反转纠偏**：
   - 查证 LeRobot 官方 B601 标定：$\theta_{\text{motor}} = 0.0\text{ rad}$ 为**完全闭合**（开口 0 mm），$\theta_{\text{motor}} = -4.712\text{ rad} (-270^\circ)$ 为**完全张开**（开口 100 mm）。纠正了传统“0为张开”的错误认知。
2. **底盘网格自碰撞摩擦死锁排除**：
   - 发现官方 STL 碰撞网格中 `base_link` 与 `link1` 在转台结合处有 3 mm 几何穿透重叠，导致此前旋转锁死在 $2.99^\circ$。在 XML 中配置 `<exclude body1="base_link" body2="link1"/>` 彻底解除机械自锁。
3. **消除“西瓜籽效应”的高摩擦接触垫**：
   - 原 STL 指尖三角网格接触产生穿透与挤压滑脱，改用平整矩形橡胶垫碰撞体（$\mu = 6.0$，`solref="0.006 1"`），实现了稳定的刚体摩擦夹持。
4. **解析重力补偿消除 30Hz 伺服下垂**：
   - 在 30Hz 控制循环注入 MuJoCo 解析重力项（`d.qfrc_applied[6:12] = d.qfrc_bias[6:12]`），大幅提升大臂大悬臂状态下的轨迹跟踪精度，关节误差 $< 1^\circ$。

### 4. 服务器微调训练状态核验
- **训练全流程完成**：`smolvla_b601_v1_resume_20261114T032711Z_2506628` 已完整跑完 **5000 步**。
- **权重产物**：`/data/user/wangminghang/sirui_pj/b601_isaac_vla/outputs/train/smolvla_b601_v1_resume_20261114T032711Z_2506628/checkpoints/`
  - 检查点：`002500`、`003000`、`003500`、`004000`、`004500`、`005000`（`last -> 005000`）。
  - 最优模型：`004000`（`eval_loss: 0.1109`），全部 560 个参数张量均通过有限值自检。
- **评估资源授权**：已确认服务器 **GPU 4**（A800 80GB，UUID `GPU-7b752a3c-f3ce-5a6a-ce21-e884d218280d`）利用率为 0%，空闲显存 >73 GB，可随时部署轻量推理服务。

---

## 二、关键文件清单与索引

| 类别 | 文件相对路径 | 说明 |
|---|---|---|
| **Task 1 仿真场景** | `assets/b601_dm/mjcf/scene_task1.xml` | 包含校准后桌面高度、白盘位置、橡胶垫与相机外参的 MJCF |
| **Task 1 回放脚本** | `scripts/replay_task1_demo.py` | 驱动示范轨迹回放并自动输出量化评估指标与视频的完整脚本 |
| **叠方块数据调研** | `scripts/inspect_stacking_data.py` | 叠方块数据集的 Parquet 分块与 Episode 索引检查脚本 |
| **训练完成质检** | `reports/dataset_v1_training_completion.json` | 服务器 5000 步微调训练完成度、Loss 与 Checkpoint 质检数据 |
| **原实施方案** | `C:\Users\kiki\.gemini\antigravity\brain\df7daa75-2cd4-4db9-a86d-73f12806e08a\b601_mujoco_eval_plan.md` | 完整的技术调研、接口规范与验收门禁文档 |

---

## 三、接手 Agent 的后续任务执行指南 (Next Steps)

根据用户明确指令：**“这个放置的任务，如果做成功了，就把叠方块的任务也给做了”**。由于 Task 1 已彻底通过物理验收，接手 Agent 需按以下步骤继续推进：

### 1. 叠方块任务（Block Stacking）仿真场景搭建与物理重放验证
- **数据集特征**：
  - 数据源：`05_Wangzhaowu__rebot_b601_rs_single_arm_block_stacking`（Task 3~22，共 60 段示范，35,185 帧）。
  - 推荐基准任务：Task 3（`stack the light blue block on the green block`，如 Episode 185）或 Task 4。
  - 注意事项：采集臂为 **B601-RS** 版。检查并确认 RS 与 DM 在连杆长度和夹爪传动上的差异，适配或建立 `assets/b601_rs/` 或在 DM 基础上设置兼容碰撞体。
- **产出要求**：
  - 创建 `assets/b601_dm/mjcf/scene_task_stack.xml`（包含绿方块底座与浅蓝方块待夹持体，方块边长约 40mm）。
  - 编写并运行 `scripts/replay_stacking_demo.py`，实现示范轨迹下的成功物理重放（方块抓起、平移并平稳叠放在底座方块上）。

### 2. 标准仿真环境封装（Gym-like API）
- 在 `src/b601_vla/sim_env.py` 中封装标准交互类 `B601MuJoCoEnv`：
  - 支持 `scene_task1.xml` 与 `scene_task_stack.xml`。
  - `reset(seed=None)`：支持在抓取点附近引入小范围随机扰动。
  - `step(action_7d)`：执行 30Hz 控制循环（内置重力补偿与子步步进），返回：
    - `observation.state`（7 维 float32）
    - `observation.images.external`（640×480×3 uint8）
    - `observation.images.wrist`（640×480×3 uint8）
  - 包含 `check_success()` 判定函数（抓起、放置、堆叠稳定）。

### 3. 服务器推理接入与模型对比评测
- 在服务器 **GPU 4**（严禁干扰 GPU 0 或其他进程）启动轻量推理服务（如基于 Flask/FastAPI 或 Socket 的 `scripts/serve_smolvla_eval.py`）。
- 对比模型配置：
  - **基线模型**：`models/SmolVLA-base/`（配置正确的 7D+双路相机接口，使用训练统计做 Mean/Std 归一化）。
  - **微调模型**：`outputs/train/smolvla_b601_v1_resume_20261114T032711Z_2506628/checkpoints/004000` 及 `005000`。
- 运行闭环测试（如固定 20 组随机种子），记录并汇总：抓起率、放置/堆叠成功率、碰撞/超时情况，生成对比评估 MD 报告。
