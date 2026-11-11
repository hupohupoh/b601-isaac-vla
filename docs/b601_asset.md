# B601-DM 官方资产静态核验

2026-11-11：已下载固定版本的最小 DM 子集，并以独立 OpenUSD 25.11 打开 USD、解析 URDF。没有启动 Kit、Isaac Sim、GPU 物理或真机；运行时 articulation、位置伺服、关节方向、夹爪开闭、接触与抓放均未验证。现有 canonical 映射及其 validated 标志没有改动。

## 来源与完整性

来源为 [Seeed-Projects/reBot-Isaacsim 固定提交](https://github.com/Seeed-Projects/reBot-Isaacsim/tree/51aa87625e6aaa1ccb8514b0d0c66e3aa1c711bf)，SHA `51aa87625e6aaa1ccb8514b0d0c66e3aa1c711bf`。本地保存 `sources/reBot-Isaacsim/`：

- `usd/reBot_B601_DM/` 下全部 9 个 USD 文件。
- `urdf/reBot_B601_DM/urdf/reBot_B601_DM.urdf`。
- `urdf/reBot_B601_DM/config/joint_names_reBot_B601_DM.yaml`。
- 根 `LICENSE`、`README.md`；许可证为 MIT，Copyright 2026 Seeed Studio。

共 13 个文件、14,264,460 字节。每个文件均核对 `SHA1("blob " + 字节数 + NUL + 原始内容)`，与完整 Git tree 的 blob SHA1 一致；同时记录 raw 固定 SHA 下载链接、字节数、SHA256，见 `reports/b601_asset_static.json`。没有下载 RS 资产、export.log 或任何 STL。

## USD 组合与依赖

入口为 `sources/reBot-Isaacsim/usd/reBot_B601_DM/reBot_B601_DM.usda`，default prim 为 `/reBot_B601_DM`。默认 Physics variant 为 `physx`，另有 `physics`、`mujoco`、`none`。

| 文件（相对 DM USD 目录） | 引用／子层 |
|---|---|
| `reBot_B601_DM.usda` | `payloads/base.usda`；Physics variants 指向 `payloads/Physics/{physx,physics,mujoco}.usda` |
| `payloads/base.usda` | `instances.usda`、`robot.usda` |
| `payloads/instances.usda` | `geometries.usd`、`materials.usda` |
| `payloads/Physics/physx.usda` | 同目录 `physics.usda` |
| `payloads/Physics/mujoco.usda` | 同目录 `physics.usda` |
| `payloads/Physics/physics.usda` | 无外部层引用 |
| `payloads/robot.usda` | 无外部层引用 |
| `payloads/geometries.usd` | 无外部层引用 |
| `payloads/materials.usda` | 无外部层引用 |

逐层 `GetExternalReferences()` 所列引用均存在且位于下载子集。`UsdUtils.ComputeAllDependencies` 返回 9 个 layer、0 个附加 asset、0 个 unresolved；USD 路线无需补 STL。URDF 保留 `package://reBot_B601_DM/meshes/*.STL` 引用，本次只作 XML 解析，不能将这个精简子集称为可独立导入的完整 URDF 包。

USD 元数据为 `metersPerUnit=1`、`kilogramsPerUnit=1`、Z-up。USD 旋转限位是度；URDF 是弧度。未来使用 Isaac articulation tensor API 时必须另行核对其弧度契约，不能把 USD 限位数值直接当 rad。

## 关节与驱动

| 关节 | 类型 | URDF 位置范围 | USD 位置范围 | 已写入 USD 的 drive maxForce |
|---|---|---|---|---|
| `joint1` | revolute | −2.8～2.8 rad | −160.42818～160.42818° | angular 27 N·m |
| `joint2` | revolute | −3.14～0 rad | −179.90875～0° | angular 27 N·m |
| `joint3` | revolute | −3.14～0 rad | −179.90875～0° | angular 27 N·m |
| `joint4` | revolute | −1.87～1.57 rad | −107.14310～89.95438° | angular 7 N·m |
| `joint5` | revolute | −1.57～1.57 rad | −89.95438～89.95438° | angular 7 N·m |
| `joint6` | revolute | −3.14～3.14 rad | −179.90875～179.90875° | angular 7 N·m |
| `gripper_joint1` | prismatic，左指 | 0～0.0715 m | 0～0.071500003 m | linear 100 N |
| `gripper_joint2` | prismatic，右指 | 0～0.0715 m | 0～0.071500003 m | linear 100 N |

URDF 另有 `gripper_joint` 固定连接 link6→gripper_link；USD 另加 `root_joint` 固定关节，合计 10 个 joint prim。六臂关节依次连接 base_link→link1→…→link6，两手指从 gripper_link 分叉。

URDF 中 joint2 的轴为局部 −Z，其余臂关节为 +Z；USD 六臂关节均为局部 Z，但 localRot0/localRot1 编码了坐标变换。不能仅对比 axis 字符串认定正方向相同或相反，运行时仍需逐关节小角度验证。

八个驱动只显式写入 maxForce；type、stiffness、damping、targetPosition、targetVelocity 未写入。独立 OpenUSD 读取的 fallback 为 type=`force`、stiffness=0、damping=0、target=0。这不是已配置好的位置伺服器；后续任务包装层需要显式配置合适驱动参数并做负载测试。

URDF 没有 `<mimic>`，组合 USD 也未发现 mimic 属性。配置 YAML 分别列出两个手指关节，开头还有一个空字符串，不能直接把这个列表当 tensor DOF 顺序。后续 7 维“六臂＋一个夹爪”接口需要显式联动两指；0=闭／1=开的端点含义和两指同值运动方向仍待验证。0.0715 m 是每个滑动关节的范围，不能直接称为夹口净开度。

## 需要保留的问题

- USD `physxJoint:maxJointVelocity`：前三臂为 2864.789，后三臂为 11459.156，对应 URDF 的 50／200 rad/s 转成 deg/s。两根线性手指也写成 859.4367，而 URDF `velocity=15`；两者比值约为 180/π，提示线性速度可能套用了角速度转换。保持原资产不变，后续在任务包装层核对并设置保守线性限速。
- 发现 10 个带质量的 link，总质量约 4.9291 kg；发现 10 个 collision mesh instance proxy，均配置 `convexHull`。这些只证明有作者参数与碰撞标记，不证明惯量合理、凸包保留夹爪凹槽、摩擦可靠或接触稳定。
- 基座有 `PhysicsArticulationRootAPI`。独立 OpenUSD 可以读取作者写入的 PhysX／Isaac schema 名称和属性，但本次没有加载对应运行时插件，因此没有验证其有效性。
- 入口文件还保存了顶层 `Render`／viewport 设置。后续可在干净场景中仅引用 `/reBot_B601_DM` 这个 prim，避免将保存的 viewport 状态当作任务配置；本次未修改原文件。

## 复现与下一步

只做本地静态复检，不连接网络：

```powershell
Set-Location 'C:\Users\kiki\Documents\ChatGPT\rebot\sirui_pj\b601_isaac_vla'
& 'F:\isaacsim\env_isaacsim\Scripts\python.exe' -I -B .\scripts\inspect_dm_asset.py
```

首次获取缺失文件可加 `--download`，只访问上述固定 SHA 的 raw URL。已有文件会重新验 hash，发现不一致直接失败，不覆盖修改后的文件。脚本只导入独立 `pxr`，没有 `isaacsim`、`omni` 或 `SimulationApp` 导入。

本机两次相机验证都未通过，按用户指示停止进一步 Isaac 运行。静态资源现已准备好；等待用户租用 GPU 后，先在干净且受支持的固定版本组合重做 RGB smoke，再验 articulation DOF、固定基座、关节方向、伺服驱动、两指联动和碰撞。通过这些检查后才开展抓取物理试验。
