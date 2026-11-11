# 学校高算平台 Isaac 相机测试：未通过

日期：2026-11-11，Asia/Shanghai。使用用户现有学校账号、Slurm 和现有镜像；没有修改驱动、系统、镜像或其他项目，没有启动训练。

## 结论

**现有 `biped-sandbox.sif` 中的 Isaac Sim 6.0.0-rc.59，搭配学校 RTX 4090 D 节点驱动 550.54.14，不能正常生成本次 RTX 相机图像。**

这是实际提交作业后的结果：CPU／Fabric 时间推进正常，45 次预热和 12 次采集全部执行，但 12 次 RGB 均为空，未生成 PNG。RTX renderer 在日志中明确拒绝当前驱动，不是本次观察到的显存耗尽。

## 环境与资源

| 项目 | 实测 |
|---|---|
| 登录节点系统 | CentOS 7，kernel 3.10.0-1062.el7 |
| 调度 | Slurm，`gpu4090` 队列，计算节点 `gpu03` |
| 容器工具 | Singularity CE 4.1.4-1 |
| 现有镜像 | `/share/home/2242211591/biped-sandbox.sif` |
| 容器系统 | Ubuntu 24.04.3，glibc 2.39，Python 3.12.13 |
| Isaac Sim | `6.0.0-rc.59+release.41464.5f2772bc.gl` |
| GPU | RTX 4090 D，NVML 总显存 24,564 MiB |
| 宿主驱动 | 550.54.14 |
| GPU 作业资源 | 1 GPU、4 CPU、24GiB 主存，8 分钟调度上限，子进程 360 秒上限 |
| 新工程目录 | `/share/home/2242211591/sirui_pj/b601_isaac_vla` |

参考了用户已有 `SLURMlog/test_biped.sh`、`cross_stick_p3/hpc/train_walk_stop_cross.sh` 和相应播放脚本。仅复用队列、账号、镜像和容器启动方式。

## 作业与设备匹配

- `1728213`：初始环境预检，完成，5 秒。
- `1728215`：Vulkan／NVML UUID 映射预检，完成，5 秒。
- `1728220`：真实相机测试，失败，3 分 45 秒。
- `1728229`：仅 CPU 镜像版本检查，完成，2 秒，无 GPU 申请。

前两个预检与相机作业均通过调度系统申请单卡，GPU 队列作业累计墙钟约 3 分 55 秒；这不是平台费用结算结果。

容器能打开全部八张 GPU 的设备文件，不能把 `CUDA_VISIBLE_DEVICES` 当作 Vulkan 隔离保证。因此每次作业内都读取 Slurm 的分配，使用 Vulkan physical-device UUID 与 NVML UUID 匹配，再传入 `active_gpu`，未硬编码卡号。相机作业实际获得：

- Slurm GPU index：2。
- UUID：`GPU-364295af-77d4-af46-d321-c1a57fc2870a`。
- Vulkan index：2。
- Kit 的 GPU 表确认仅该卡为 `Active Yes:0`。
- 启动前该卡约 1MiB／0%，测试采样峰值 586MiB；监控没有触发其他进程或越界卡冲突。

Vulkan 枚举只创建 instance 并读取 physical-device properties，没有创建逻辑设备或提交图形队列。进程监控只允许结束本项目启动的子进程组。

## 出图结果与直接原因

场景为本地生成的红色方块、光源和相机，128×128。没有机器人、外部资产、模型推理或示范数据。使用 CPU SimulationManager 推进 Fabric，再由 RenderingManager 渲染，避免此前纯静态渲染缺失时钟的歧义。

结果文件：`rgb_1728220/result.json`；最后采集时 CPU 与 Fabric 时间均为约 0.98333 秒，但 12 个 RGB buffer 的 shape 均为 `[0]`。`valid_rgb_frames=0`，PNG 数为 0。

`rgb_1728220_console.log` 中记录：

```text
Reason for failure: R550 Omniverse RTX driver requirement on Linux
Installed driver: 550.54.14
The unsupported driver range: [0.00, 550.90.07)
The recommended drivers:
- 580.95.05
rtx driver verification failed.
HydraEngine rtx failed creating scene renderer.
```

这里的 550.90.07 是日志针对 R550 分支给出的该项检查阈值；不能据此保证只升级到这个数值就满足全部软件需求。580.95.05 是当前镜像日志的推荐值，不是已经在本平台验证过的配置。

应用的 close 调用返回并写出了失败报告，随后解释器退出期间发生 SIGSEGV，父进程记录返回码 `-11`。Slurm 作业为 FAILED，不能把“完成了步数”或“应用启动成功”算作出图成功。后续脚本已加 `ulimit -c 0`，未为这一改动重复 GPU 测试。

## 其他观察与证据边界

- OmniHub 子进程启动失败会产生重试警告，但应用最终完成初始化；本次直接阻塞渲染的是明确的驱动验证错误。纯本地测试若需减少 Hub 开销，可按 NVIDIA Client Library 文档在进程启动前设置 `OMNICLIENT_HUB_MODE=disabled`，本次作业未使用该改动。
- 现有 `biped-train.sif` 能进入容器执行 `/bin/cat`，但读取 `/isaac-sim/VERSION` 返回 Permission denied。其 Isaac 版本未确认，也没有拿它做 GPU 测试；见 `image_versions.json`。
- 不能由本次结果认定该平台所有 Isaac 版本都不能出图。后续需要管理员解决当前驱动兼容，或另行验证支持该旧驱动的软件组合。本次没有绕过驱动检查，也没有下载或重建新镜像。
- 收尾 `squeue -u 2242211591` 无本账号作业。所有本次 Slurm 分配已经结束；没有关闭其他人的任务。
- 新增脚本的 CPU 检查通过：主测试集 53/53、学校相机检查 8/8，见 `cpu_checks.json`／`.log`。实际 GPU 出图测试仍为未通过，不能用这些 CPU 结果替代。

## 复现入口

在学校平台中：

```bash
cd "$HOME/sirui_pj/b601_isaac_vla"
sbatch hpc/school/preflight.sbatch
sbatch hpc/school/render.sbatch
```

脚本每次重新匹配调度分配的 GPU，不复用上述旧卡号。当前驱动问题未解决时，预期相机测试仍不能通过。原始日志和 JSON 保存在本报告同目录。
