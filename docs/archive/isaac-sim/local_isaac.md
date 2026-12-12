# 本机 Isaac P0 最小相机核验

2026-11-11：本机两次 64×64 / 8 次采集试跑均未通过。第一次返回空 RGB，第二次在父进程超时后结束。按用户指示停止进一步本机 Isaac 运行，等待用户租用 GPU；没有得到有效相机出图。

## 已定位的安装

| 项目 | 本机证据 |
|---|---|
| Python | `F:\isaacsim\env_isaacsim\Scripts\python.exe`，`--version` 实测 3.12.10 |
| Isaac Sim | 同一环境的包元数据 6.0.1.0；`Lib\site-packages\isaacsim\VERSION` 为 `6.0.1-rc.7+release.42383.32955d8d.gl` |
| Isaac Lab | `F:\IsaacLab`；根 `VERSION` 为 3.0.0；已安装 editable 核心包和源码 `config/extension.toml` 为 10.0.0 |
| PyTorch | 该环境包元数据 `2.11.0+cu128`；未在本次调查导入或执行 GPU 计算 |
| GPU | 上层 P0 已测 RTX 3050 Laptop 4GB，驱动 610.74 |
| 进程 | 本次只读检查未发现 Isaac、Kit、Python、Omniverse 后台进程；正式启动前应重查 |

Lab 根目录没有 `.git`，无法给出其提交 SHA。该源码已使用 `isaaclab_physx` 等新分包，不能据此声称兼容 LeIsaac 的 Sim 5.1 / Lab 2.3 / Python 3.11 组合。

`F:\rebotpj\sources\reBot-Isaacsim` 和 `rebot-arm-dli-isaacsim` 共仅 8 个源码快照文件；当地核查笔记明确不含完整 USD 资产和运行环境，且现有快照是 RS 路线。初始核查范围未发现 LeIsaac 包或 B601-DM USD/URDF，没有递归搜索全部磁盘。随后在本项目 `sources/reBot-Isaacsim/` 新下载了固定提交的 DM 最小子集，见 `b601_asset.md`；这不改变 F 盘原安装。

## 脚本范围与 API 依据

`scripts/isaac_camera_smoke.py` 直接使用已安装的 `from isaacsim import SimulationApp`、启动后的 `omni.replicator.core`、`pxr.UsdGeom.Camera`，避免混入 Lab 版本迁移。导入脚本本身不会启动 Kit。

API 已静态对照本地 `isaacsim.simulation_app/.../simulation_app.py` 与 `omni.replicator.core-1.13.27+110.1.1.wx64.r.cp312/.../scripts/{create,annotators,orchestrator}.py`。`rep.create.render_product` 接受相机路径、分辨率和 `render_vars`，`get_annotator("rgb")` 附加到单个 render product，`orchestrator.step` 等待该帧后读取。没有运行时验证。

场景只包含本地生成的红色方块、一个远光源和一个 USD 相机，不引用网络资产，不创建机器人、物理任务或 VLA 进程。默认 64×64、单 RGB、20 次 capture；可选 128×128，帧数强制限制 1–20。Kit 启动和 Replicator 内部仍会有初始化更新，20 是请求采集次数上限，不是所有内部渲染更新的上限。

配置使用 headless、单 GPU、禁用 viewport 更新、RaytracedLighting、AA=0（关闭 DLSS）、关闭 DLSS 帧生成、AI 降噪、间接光、反射、AO 和阴影。无需增加任何依赖。首次着色器编译时间不能由帧数限制；父进程必须管理整个进程树的墙钟 timeout。

### 第一次试跑证据与最小修订

首次结果位于 `reports/local_camera/20261111T040258_414176Z/`，父进程记录在 `reports/local_camera_launcher.json` 和 `.log`。151.39 秒后进程退出码 1，8 次 RGB 数组均为空（shape `[0]`）。脚本主动报告无有效 RGB，未发生 Python API 导入或签名异常。

Kit 识别到驱动 610.74、Vulkan 和 RTX 3050 Laptop（3962MB）。父进程采样总显存峰值 1246MiB，日志没有 OOM、设备丢失或 Vulkan 内存错误；这次失败不能归因为已证实的 4GB 显存耗尽。日志同时记录 `_wait_for_viewport` 等待 240 次后超时，发生在 RGB 采集之前。

本地 `isaacsim.core.rendering_manager/impl/rendering_manager.py` 的 `_ensure_fabric_simulation_time()` 明确说明：多速率渲染在缺少 Fabric `/ExternalSimulationTime` 时可能停滞，render-only 路径需要补种时钟。当前脚本不初始化或推进物理；上游 `isaacsim.exp.base.kit` 默认启用 `rtx.hydra.supportMultiTickRate=true`。这是与现象吻合的待验证假设，尚未在运行中直接检查 Fabric 时钟。

修订仅添加启动参数 `--/rtx/hydra/supportMultiTickRate=false`，其余渲染参数保持原样。另记录实际多速率开关和启动 viewport 的 frame info。第二轮记录位于 `reports/local_camera/20261111T040945_193579Z/` 及 `reports/local_camera_retry_launcher.json`／`.log`：父进程 183.44 秒超时结束自己的子进程；结果停在 `capturing`，没有任何帧，实际 `multi_tick_enabled=false`、`startup_viewport_frame_info="{}"`。显存采样峰值 1322MiB，未发现 OOM 证据。因此该单变量修订未解决问题，不能将首次多速率假设写成已确认根因。

当前结论是本机相机 smoke 未通过，原因未定；不能声称 3050 的 4GB 显存已被证实不足。停止第三次试跑、不改驱动、不重装软件、不自动租卡。保留代码和两轮日志，用户租卡后仍需在干净、受支持的固定版本组合上复验。静态 DM 资产已独立下载并用 OpenUSD 检查，详见 `b601_asset.md`，不代表 Isaac 运行时物理已通过。

## 运行命令（由主进程统一执行）

```powershell
Set-Location 'C:\Users\kiki\Documents\ChatGPT\rebot\sirui_pj\b601_isaac_vla'
& 'F:\isaacsim\env_isaacsim\Scripts\python.exe' -B .\scripts\isaac_camera_smoke.py --size 64 --frames 20
```

不需要启动 Isaac Lab wrapper，也不需要切换或安装环境。若 Isaac Sim 首次启动要求 EULA，按实际授权处理；本脚本不设置接受条款的环境变量。

脚本产物都写入项目下 `reports/local_camera/<UTC运行时间>/`：`result.json`、`kit.log`、`scene.usda`、最多 20 张 PNG，以及失败时的错误文本。调用方应把 stdout/stderr 同样重定向到 `reports/local_camera/`。Kit 自身可能继续使用现有的系统缓存目录；本脚本不更改已有安装或全局缓存配置。

通过条件仅为至少一张尺寸正确、uint8、非恒定且包含红色像素的 RGB 图像；统计和每帧有效标记见 JSON。应人工打开 PNG 确认方块图像，并由父进程确认退出码和显存监测。此 smoke 不是 5 秒 RGB 视频验收，也不证明 B601 物理抓取、LeIsaac 兼容或 VLA 闭环已通过。

## 4GB 显存的预期与下一步

64×64 单相机减少图像缓冲区，但不能显著降低 Kit/RTX/驱动的基础显存成本。没有可靠证据支持本安装可在 4GB 内完成启动，也不承诺具体 GB 数；应记录启动前、启动峰值和退出后的显存。即使本 smoke 成功，本机仍只用于极小验证，正式任务使用 RTX 24GB 机器。

当前已触发停止条件：保留两轮日志和静态资产，等待用户租 GPU。后续主进程先做有限 64×64 RGB 复验并监测显存；不自动升级到现有双相机 640×480、多 annotator 的 Lab tutorial。租用资源、切换设备和修改驱动均不由脚本自动执行。
