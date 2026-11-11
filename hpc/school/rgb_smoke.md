# School HPC 最小 RGB smoke

脚本已经过 CPU 边界测试和语法检查，**尚未运行 Isaac**。只有主协调进程在 Slurm 分配与 Vulkan/NVML UUID 映射核验完成后才可运行。它不跳过驱动检查，不修改驱动、镜像、系统 Python 或 Slurm GPU 分配。

## 入口与边界

在原项目结构中运行 `hpc/school/rgb_smoke.py`；`--output-dir` 必须在该项目根目录内且不能已有 `result.json`。解释器使用学校镜像现有 `/isaac-sim/python.sh`，不要使用本机 3050。

```bash
/isaac-sim/python.sh /PROJECT/hpc/school/rgb_smoke.py \
  --output-dir /PROJECT/reports/school/UNIQUE_RUN/rgb \
  --active-gpu VULKAN_INDEX_FROM_COORDINATOR \
  --size 128 --warmup 45 --frames 12
```

`PROJECT`、独立运行目录及真实 Vulkan index 由主协调进程替换。active GPU 为必填非负整数，没有默认 GPU 0；脚本保留 Slurm 的设备环境，不自行重写 `CUDA_VISIBLE_DEVICES`。镜像可见所有设备的情况下，**不能只因 CUDA_VISIBLE_DEVICES 已设置便启动**。由协调进程在外部验证所选 Vulkan 设备 UUID 等于调度分配卡，并提供整体进程树 timeout。

分辨率只允许 128 或 256；warmup 30–60 次，采集 3–60 次。只有一个本地红 cube、一个远光源和一个相机，无外部 USD、网络资产、机器人或 VLA。空物理场景由 CPU 推进；cube 不加刚体，其采集阶段每帧 7° 的转动是程序写入 USD 的测试动画，不能称为机器人运动或物理演示。

## 与此前本机失败方案的区别

使用官方 `SimulationManager.setup_simulation(dt=1/60, device="cpu")`、`enable_fabric(True)`、`initialize_physics()`，并以 `RenderingManager.set_dt(1/60)` 对齐应用时钟。每次 warmup／采集均执行：

1. `SimulationManager.step(update_fabric=True)`，显式推进 CPU 物理和 Fabric 更新。
2. `RenderingManager.render()`，由正式渲染路径执行一次应用更新。
3. 读取 `/ExternalSimulationTime.omni:time` 和仿真时间，要求非空、与本步 CPU 时间一致且 CPU 时间严格增加。
4. 采集阶段直接读取已附加的 RGB annotator；不使用 `rep.orchestrator.step()`。

没有手写 Fabric 时钟，没有临时私有 API fallback，也没有关闭 multi-tick 掩盖时钟问题。`api_fallback_used=false` 写入报告；缺少 API 或时钟异常直接失败。保持 viewport 更新，headless 窗口布局尺寸为 640×480，但实际相机和默认 render 尺寸为 CLI 指定的 128×128／256×256；避免把隐藏窗口布局压缩成 64×64。关闭 DLSS（AA=0）、帧生成、AI 降噪和 AO，单 GPU、两 CPU 线程。驱动兼容性与实际出图仍须在学校运行验证。

## 官方源码依据

本机现有源码静态依据位于 `F:\isaacsim\env_isaacsim\Lib\site-packages\isaacsim`：

- `exts/isaacsim.core.rendering_manager/docs/Overview.md`：示范 `SimulationManager.setup_simulation` 与 `RenderingManager.set_dt` 配套，以及 `RenderingManager.render()`。
- `exts/isaacsim.core.rendering_manager/isaacsim/core/rendering_manager/impl/rendering_manager.py`：`render()` 会调用 `_ensure_fabric_simulation_time()` 后更新 app，文档说明缺少 `/ExternalSimulationTime` 会令 multi-tick 渲染停滞。本脚本通过 CPU 物理时钟推进，避免只补种静态 0。
- `exts/isaacsim.core.simulation_manager/isaacsim/core/simulation_manager/impl/simulation_manager.py`：`setup_simulation` 接受 CPU device；`step(update_fabric=True)` 明确执行 Fabric 更新；CPU device 禁用 GPU dynamics。
- 同扩展 `tests/test_simulation_manager.py::test_multi_tick_simulation_time_update`：检查 Fabric 时钟随着物理步递增，且与 SimulationManager 时间相符。
- `extsDeprecated/isaacsim.sensors.camera/isaacsim/sensors/camera/camera.py::initialize/get_rgb`：官方相机内部同样通过 `rep.create.render_product`、RGB annotator 和 `get_data()` 取得渲染缓冲。本脚本直接使用这条基本读取路径，不实例化已弃用的 Camera 包装类。

以上本机源码为 Sim 6.0.1；主协调进程已在学校 6.0.0-rc.59 镜像静态确认 `setup_simulation`、`initialize_physics`、`step`、`RenderingManager.render` 签名。`enable_fabric`、`set_dt`、`get_device`、`is_fabric_enabled` 仍应在提交前一并确认；脚本不自动更换 API 或版本。

## 证据与通过条件

输出包括 `kit.log`、`scene.usda`、`result.json`，以及每个采集步的 `frame_NNN.json` 和有效格式 RGB 缓冲的 `rgb_NNN.png`。不会以程序绘制的假像素补图；PNG 编码器仅保存实际 annotator 返回的数据。

每帧检查 uint8／尺寸，拒绝空图、纯黑、整屏红，要求中心区域有有界红色物体。至少 3 帧有效，并且清理与 `app.close` 正常完成，才返回 0／`passed_rgb_smoke`。相同 PNG 不构成失败：静态场景本来允许多帧相同；不同像素 hash 数量仅作诊断。cube 动画的记录是请求姿态，不声称它已经完成精确数据时序标定。主协调进程应打开 PNG 人工确认可识别 cube。

任何异常记录失败 JSON，不能将 `starting`、`warming_up`、`capturing`、`captured_pending_shutdown` 当通过；父进程若 timeout，应以父报告为准。通过此项也不代表 B601 资产、抓放任务、数据集或 VLA 闭环通过。

CPU 检查：

```powershell
python -I -B -m unittest discover -s hpc/school/tests -v
```

测试覆盖无 GPU／NumPy 导入、必填显卡参数、越界输出前拒绝无效参数、无效图像拒绝、中心红物体检测、PNG 的维度／CRC／解压字节、至少三帧通过门槛。没有在本机或学校启动仿真。
