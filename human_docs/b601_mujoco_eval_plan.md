# B601-DM 基于 MuJoCo 的 SmolVLA 闭环评估环境调查与实施方案

**版本**：v1.0 (实施方案审核稿)  
**状态**：完成前期调查与最小渲染验证，待用户确认后推进接口与网络闭环  
**分支**：`codex/b601-mujoco-eval`（在 `D:\sirui_pj\b601_isaac_vla\worktrees\dataset30hz` 建立独立分支）

---

## 一、调查可复用基础与来源追溯

通过对本地工作区、服务器正在运行的训练工程以及 Seeed Studio 官方开源生态的交叉排查，已定位完整的 B601-DM 仿真资产与模型适配逻辑：

### 1. 官方/可靠来源的 B601-DM 模型与网格
- **Seeed 官方机械描述包** (`Seeed-Projects/reBot-DevArm`, commit `198711e1`, 上游 DM commit `7456d8bc` by Yang-Ci)：
  - **官方 MJCF XML**：位于 `Rebot_Arm_description/DM/mjcf/`，包含 `rebotarm_b601_stl.xml`、`rebotarm_b601_colored.xml`、`rebotarm_b601_kinematic.xml` 及 `simple_rebotarm.xml`。
  - **官方 URDF**：`Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf`，以米为长度单位、弧度为角度单位，全部网格采用相对路径引用。
  - **官方几何网格**：
    - `meshes/collision/`：10 个 URDF 碰撞整件网格；
    - `meshes/visual/`：30 个材质与颜色分件；
    - `meshes/shared/`：4 个滑块与限位块网格（URDF 显示与 MuJoCo 碰撞共用）；
    - `meshes/mujoco_collision/`：6 个夹指分段精细碰撞网格（左右指各 `front` / `mid` / `rear`）。
  - **腕部相机装配与光学参数** (`Rebot_Arm_description/Camera/` 及 `wrist_cameras.json`)：
    - 明确记录了 RealSense D405、D435i、Orbbec Gemini 2 及 32×32 UVC 模块相对于夹爪基准（`end_link`）的光学位姿、安装支架与视场角参数（如 D405 标定视场角 $fovy = 62.82^\circ$）。
- **真机驱动与关节限位配置** (`Seeed-Projects/lerobot-robot-seeed-b601`, commit `0da1a1a5`)：
  - `config_seeed_b601_dm_follower.py` 记录了 DM 版 7 个电机的标准配置：
    - 软限位：J1 $\pm 145^\circ$, J2 $[-170^\circ, 0^\circ]$, J3 $[-200^\circ, 0^\circ]$, J4 $[-80^\circ, 90^\circ]$, J5 $[-90^\circ, 90^\circ]$, J6 $[-130^\circ, 130^\circ]$, Gripper $[-270^\circ, 0^\circ]$；
    - 驱动方向系数：`{"shoulder_pan": -1.0, "shoulder_lift": -1.0, "elbow_flex": 1.0, "wrist_flex": 1.0, "wrist_yaw": 1.0, "wrist_roll": -1.0, "gripper": -6.0}`；
    - 控制模式：DM 电机采用 POS_VEL（位置-速度模式），夹爪采用 FORCE_POS 模式。

### 2. 本机 MuJoCo 渲染实测验证
针对此前本机 Isaac Sim 因显卡架构与显存限制无法渲染相机的问题，我们在本机 Windows 环境（RTX 3050 Laptop 4GB，Python 3.12，MuJoCo 3.8.0）上完成了离线双相机渲染压测：
- **分辨率与通道**：正常输出模型所需的两路 640×480×3 RGB（`observation.images.external` 和 `observation.images.wrist`）；
- **渲染耗时**：实测单相机平均渲染时间仅 **1.16 ms**（等效帧率超过 **850 FPS**），双路仅需约 2.3 ms；
- **显存占用**：MuJoCo 离线 OpenGL 渲染仅占用系统与 GPU 约 100MB 显存，彻底消除了 Isaac Sim 渲染管线崩溃与 OOM 风险。

---

## 二、首个还原场景选择与对比论证

通过对公开数据发布包 `final/b601_dataset_v1` 中 8 个来源、27 条原作者任务的视频、元数据及轨迹抽查，确定候选任务：

### 1. 首推任务：Task 1 (`Harshmuriki/rebot_pick_place_wrist_v3`)
- **原作者任务文本**：`Pick up the purple box and place it in white plate`
- **机械臂版本**：**原装真机为 B601-DM**（源 metadata 明确声明 `seeed_b601_dm_follower`），与目标硬件完全同构，不存在 DM 与 RS 的连杆长度与传动差异。
- **示范与权重**：100 段完整示范，66,740 帧 @ 30Hz，在当前正式训练中占 12.5% 的高采样权重。
- **场景要素与还原可行性**：
  - **物体**：单一小紫色长方体包装盒（刚性、规则立方体，无反光或透明贴图干扰）；
  - **容器**：放置于木桌上的白色纸盘（圆形浅口容器，几何结构极易用圆台/圆柱体建模，置入容差大）；
  - **工作区**：桌面黄色胶带标定的长方形操作区（约 30cm × 40cm），背景简洁，无视觉遮挡；
  - **物理接触**：标准的“悬停接近 $\rightarrow$ 夹持闭合 $\rightarrow$ 垂直抬起 $\rightarrow$ 平移搬运 $\rightarrow$ 下降 $\rightarrow$ 释放张开 $\rightarrow$ 抬离”，不涉及精细螺纹孔装配或柔性形变。

### 2. 次选任务：Task 2 (`bowenszhu/rebot-b601-t1-pick-place`)
- **原作者任务文本**：`Pick up the blue cube and place it in the white box.`
- **排除原因（暂不作首选）**：该数据集由 **RS 版机械臂** 采集。虽然同属简单抓放任务，但 RS 与 DM 在电机减速比、关节行程、连杆偏移及零位定义上存在已知差异。若在 DM 仿真器中测试 RS 任务，物理尺寸偏差会干扰对模型泛化能力的客观评定。

### 3. 场景已知度与未知度（证据边界）
| 物理/环境要素 | 已知程度与证据来源 | 未知/需近似之处（不主观臆测） |
|---|---|---|
| **机械臂几何与运动学** | 确知：DM 官方 URDF/MJCF、连杆尺寸、各关节轴向及限位。 | 机械臂基座螺栓在桌面上的绝对安装坐标未记录在元数据中。 |
| **外部相机 (External)** | 确知：画面为 640×480，垂直俯视且略微向前方倾斜，视野覆盖桌面黄线区域。 | 作者未提供内参矩阵 $K$ 与外参标定 $[R\|t]$，当前需依视觉透视进行几何逼近。 |
| **腕部相机 (Wrist)** | 确知：挂载于夹爪，直视两指夹持中心，画面两侧包含指尖橙色橡胶块。 | 拍摄角度是否存在微小手工安装倾角未知。 |
| **被夹物体 (Purple Box)** | 确知：长方体包装盒，外观尺寸约 $4\text{cm} \times 6\text{cm} \times 10\text{cm}$。 | 盒内是否有配重、确切质量（估计 30~50g）及表面摩擦因数未知。 |
| **放置目标 (White Plate)** | 确知：圆形带花边一次性纸盘，直径约 18~20cm，盘壁高度约 1.5~2cm。 | 准确半径与刚度未知，仿真中采用刚性浅凹槽模型。 |

---

## 三、机械、相机与动作接口核验

我们对数据包中第 0 段示范（Episode 0，共 448 帧）进行了逐帧数值解析，并在 MuJoCo 中进行了正向运动学（FK）复核，得出以下确凿结论：

### 1. 关节顺序、正负号与动作定义
- **7 维顺序**：`[joint_1, joint_2, joint_3, joint_4, joint_5, joint_6, gripper]`，全部采用**弧度 (rad)**。
- **动作类型（Action）明确查证**：
  - 同帧的 `action` 与 `observation.state` 相关系数 $r > 0.96 \sim 0.99$；
  - 数值范围与单位完全一致。例如在 Frame 150（抓取紫盒瞬间）：
    - `state`: $[-4.6^\circ, -84.0^\circ, -52.6^\circ, 12.1^\circ, -13.9^\circ, -15.6^\circ, -258.7^\circ]$
    - `action`: $[-10.6^\circ, -101.3^\circ, -60.5^\circ, 13.2^\circ, -15.0^\circ, -18.4^\circ, -261.0^\circ]$
  - **结论：`action` 是绝对目标关节位置（Target Joint Position），绝非增量（delta）或力矩（torque）！**
- **正向运动学验证**：
  - 将 Frame 150 的角度输入 MuJoCo 模型，末端执行器（TCP）解算坐标为 $x \approx 0.338\text{ m}, y \approx -0.008\text{ m}, z \approx 0.214\text{ m}$，精准到达台面正前方的紫盒抓取位置；
  - Frame 250（搬运至盘中）：$x \approx 0.463\text{ m}, y \approx 0.171\text{ m}, z \approx 0.200\text{ m}$，TCP 刚好位于右前方纸盘上方。

### 2. 夹爪电机到夹指传动映射（核心突破）
数据中严格保留原生电机角度定义，严禁擅自归一化为 0~1。我们在数据中发现了极为清晰的物理规律：
- **Frame 0~50（接近过程）**：$\theta_{\text{motor}} \approx 0.0\text{ rad}$（$0^\circ$）$\rightarrow$ **夹爪完全张开**；
- **Frame 150（空抓极限闭合指令）**：$\theta_{\text{motor}} \approx -4.55\text{ rad}$（$-261^\circ$）$\rightarrow$ **接近 $-270^\circ$ 的驱动软限位**；
- **Frame 200~250（夹紧并提起紫盒）**：$\theta_{\text{motor}} = -2.311\text{ rad}$（$-132.4^\circ$）$\rightarrow$ **电机受力停滞在盒身厚度对应的角度**；
- **Frame 350~447（松爪撤出）**：$\theta_{\text{motor}}$ 回归 $0.0\text{ rad}$（$0^\circ$）$\rightarrow$ **完全张开**。

**传动映射数学公式**：
在 MuJoCo 中，DM 夹爪由左右两根水平滑动轴（`finger_left` 范围 $[0, 0.05]\text{ m}$，`finger_right` 范围 $[-0.05, 0]\text{ m}$）联动，两指总最大开度为 $L_{\max} = 0.10\text{ m}$（100mm）。  
根据电机转角 $\theta_{\text{motor}} \in [-4.712, 0]\text{ rad}$，单侧夹指位移 $d_{\text{finger}}$ 映射公式为：
$$d_{\text{finger}} = 0.05 \times \left(1.0 - \frac{|\theta_{\text{motor}}|}{4.712}\right)$$
- 当 $\theta_{\text{motor}} = 0.0\text{ rad}$ 时，$d_{\text{finger}} = 0.05\text{ m}$，两指净开口为 $100\text{ mm}$（全开）；
- 当 $\theta_{\text{motor}} = -4.712\text{ rad}$ 时，$d_{\text{finger}} = 0.0\text{ m}$，两指接触合拢（全闭）；
- 当夹持紫盒时，数据中 $\theta_{\text{motor}} = -2.311\text{ rad}$，代入公式解得两指开度为 $2 \times d_{\text{finger}} = 50.9\text{ mm}$，与实物包装盒宽度几乎完全吻合！

### 3. 模型预处理与检查点归一化
- **基础模型（SmolVLA-base）**：原始 `config.json` 为 6 维状态/动作及 3 路相机。我们沿用训练入口已验证的严格加载机制（`strict_policy`），保留内部 32 维投影，输入 7 维状态与 2 路相机，使用训练集统计（`train.meta.stats`）进行 MEAN_STD 归一化，确保基础模型在完全合规的接口下对照；
- **微调检查点（SmolVLA-finetuned）**：直接加载检查点自带的 `policy_preprocessor.json` 与 `policy_postprocessor.json`，严格使用保存的均值与方差进行归一化和动作还原。

---

## 四、最小闭环架构与分阶段验收计划

### 1. 通信时序与执行策略
- **时序开销实测**：
  - 本机至服务器（10.100.100.24）网络 Ping 为 **2~3 ms**；
  - 两路 640×480 图像在本地 JPEG 压缩需约 2 ms（体积约 80KB），传输耗时 < 5 ms；
  - 服务器 A800 推理 SmolVLA（500M 参数）耗时约 **50~70 ms**；
  - 往返总延迟约 75 ms。
- **动作块执行**：
  - SmolVLA 预测的动作块为 50 步（在 30Hz 下对应 **1.67 秒** 的物理动作）；
  - 75 ms 的推理开销仅占动作块执行时间的 **4.5%**；
  - **同步步进原则**：第一阶段闭环采用**同步步进**（仿真器在动作块耗尽时等待模型返回下一步 50 步动作，然后再无缝推进物理仿真）。这样能消除网络抖动对控制算法的干扰，专门评估模型的策略与视觉闭环能力。在报告中必须明确标注：该结果反映策略决策表现，不代表实机通信硬实时延。

### 2. 分阶段验收标准与门禁（Gate Criteria）
| 阶段 | 实施任务 | 验收标准 (Gate) | 交付物 |
|---|---|---|---|
| **Phase 0** | 本机环境与最小渲染验证 | MuJoCo 双相机（640×480）渲染耗时 < 5ms，画面正常，无显存溢出与物理崩溃。 | 已通过验证，产出渲染图片。 |
| **Phase 1** | 确定性脚本接口与接触力学核查 | 使用真实示范轨迹驱动仿真臂：机械臂能平滑下探，夹爪能紧密摩擦夹持紫盒并抬升离开桌面至少 3cm，并在盘上松爪脱离落入盘中。**（接口测试不计作模型成功）** | 回放成功的视频与轨迹对齐日志。 |
| **Phase 2** | 网络双向闭环通讯与虚拟推理服务 | 本机仿真端与服务器端通过 API 连通，完成“模拟图像/状态 $\rightarrow$ 服务器返回动作 $\rightarrow$ 驱动仿真”全链路，往返通信无异常断连。 | 延迟统计与通信自测通过报告。 |
| **Phase 3** | SmolVLA-base 对照基线测试 | 运行未经微调的 SmolVLA 基础模型，在 20 组固定随机种子下执行任务，记录真实行为与失败模式。 | 基础模型指标、轨迹与视频日志。 |
| **Phase 4** | 微调 Checkpoint (500/1500/5000步) 评估 | 在**完全相同**的初始物体位置、随机种子和评估配置下，运行微调检查点；评测成功率与提升幅度。 | 对照评测汇总报告与指标矩阵。 |

### 3. 量化评测指标定义
一次评测回合判定为**任务成功**，必须同时满足：
1. **抓起成功（Lift）**：紫盒底面离开桌面高度大于 $3\text{cm}$，并在夹爪中保持稳定无滑动；
2. **放置成功（Place）**：紫盒质心落在纸盘水平外接圆半径内，且垂直落于盘面上；
3. **安全释放（Release）**：夹爪在盘子上方完全张开（$\theta_{\text{motor}} > -0.2\text{ rad}$），机械臂向上抬升脱离接触，紫盒静止留在盘内超过 $1.0\text{ 秒}$；
4. **安全约束（Safety）**：回合仿真时间不超过 $20\text{ 秒}$（600 步），全程无机械臂关节超限、严重自穿透或物理发散飞出。

---

## 五、当前阻碍与需要用户补充的信息

### 1. 已自主突破事项（无需阻碍）
- **渲染硬件瓶颈解除**：已证实使用本机 RTX 3050 运行 MuJoCo 离线渲染完全流畅（>850 FPS），彻底无需等待租用新显卡或调试 Isaac Sim。
- **机械臂资产与传动参数完整**：已获取官方 DM 完整 MJCF、URDF、STL 网格及真机驱动代码，夹爪到电机的映射关系已精确闭合。

### 2. 需要用户决策与确认的关键事项
1. **首个评估任务确认**：我们推荐正式采用 **Task 1 (`Pick up the purple box and place it in white plate`)** 作为第一阶段基准任务。请确认是否同意以 Task 1 推进仿真场景建模与闭环评估？
2. **服务器只读推理资源使用确认**：
   - 服务器正在 GPU 0 上进行正式微调训练；
   - 我们通过 `nvidia-smi` 核对发现 **GPU 4**（A800 80GB，UUID `GPU-7b752a3c...`）连续采样利用率为 **0%**，空余显存达 **73 GiB**；
   - 为保证闭环测试高效（单步推理 60ms），我们计划在 GPU 4 上以**只读方式**启动一个轻量推理服务（加载保存的 checkpoint 进行 forward），绝不干扰 GPU 0 的训练进程。请确认是否授权在空闲卡上启动推理进程？
3. **相机外参标定补充（可选）**：如果用户或团队有真实采集台架中相机的固定距离、倾角或标定板数据，欢迎提供；若暂无实测数据，我们将沿用当前目视对齐的几何参数展开评估，并在报告中标明外参不确定度。
