# P0 执行状态

更新日期：2026-11-11。项目已经开始实施；原审核稿中的“尚未启动”仅保留为历史版本。

## 当前结论

本机 RTX 3050 的 Isaac 最小 RGB 核验尚未通过。按照用户指示，停止后续本机 Isaac 运行，等待用户租用 RTX 机器后复验；当前没有租用或购买算力。其他不依赖仿真渲染的准备工作继续。

本轮已完成官方 DM 资产静态准备、数据约定检查，以及 A800 上 SmolVLA／GR00T N1.7 的真实权重加载和单次合成输入前向。尚未完成 B601 物理任务、B601 策略适配、示范生成或训练。接续工作首先需要可用的 Isaac 相机和物理场景。

| 项目 | 当前状态 | 证据 |
|---|---|---|
| 本地独立工程目录 | 已创建 | `sirui_pj/b601_isaac_vla`，独立 Git 仓库 |
| 远端独立目录与 SSH | 已核验 | `/data/user/wangminghang/sirui_pj/b601_isaac_vla` |
| 本地版本 | 已记录 | `local_environment.json`；Sim 6.0.1.0，Lab 根版本 3.0.0／核心包 10.0.0，Python 3.12.10 |
| A800 环境与占用 | 已记录 | `remote_environment.json`；Ubuntu 22.04.5，驱动 595.84 |
| 数据契约、GPU 保护、模型启动边界 | CPU 测试通过 | 原 P0 为 45/45；新增学校测试后，主测试集 53/53、学校相机检查 8/8，见 `hpc/cpu_checks.json` / `.log`。这些不是渲染成功证据 |
| A800 CUDA 运行 | 实测通过 | `cuda_guard.json` / `cuda_smoke.json`；FP32、BF16 512×512 矩阵计算均正确，子进程退出码 0 |
| B601-DM 官方资产 | 静态检查通过 | `b601_asset_static.json`；13 个文件哈希匹配、9 个 USD 层依赖闭合；未做运行时物理验证 |
| SmolVLA 真实权重加载与前向 | 实测通过 | `vla_guard.json` / `vla_model_smoke.json`；原生 6 维合成输入，1 次预测，输出有限，退出码 0；不是 B601 策略验证 |
| GR00T 真实权重加载与前向 | 实测通过 | `groot_guard.json` / `groot_model_smoke.json`；原生 DROID 合成输入，1 次预测，40 步输出全部有限；不是 B601 策略验证 |
| Cosmos 骨干权重 | 两端完整且校验通过 | 两端 10 文件共 4,888,970,298 bytes，模型 SHA256 与官方一致；见 `cosmos_download.json` / `cosmos_remote_download.json` |
| 本机中转权重存储 | 已迁移 D 盘 | `model_storage.json`；原工程 `models` 为 junction，大权重实际位于 `D:\sirui_pj\b601_isaac_vla\models` |
| 学校 Slurm RTX 4090 D 相机 | 实测未通过 | 作业 `1728220`，Sim 6.0.0-rc.59／驱动 550.54.14，RTX driver verification failed；12 次 RGB 均为空，见 `hpc/school_hpc_test.md` |
| B601 物理抓放、有效示范、训练、闭环成功率 | 尚未验证 | 当前没有这几项的成功结果 |

## 本机相机实测

相同解释器：`F:\isaacsim\env_isaacsim\Scripts\python.exe`。场景为单个红色方块和单相机，64×64，8 次请求采集，无机器人、无网络资产。

1. 首次运行：151.39 秒，退出码 1，8 次均得到空图像数组；显存采样峰值 1246 MiB。见 `local_camera_launcher.json`、`local_camera_launcher.log` 和 `local_camera/20261111T040258_414176Z/result.json`。
2. 单变量复测：依据本地上游源码关闭无物理时钟场景的 `supportMultiTickRate`。应用启动成功，但采集调用未完成；父启动器约 183.44 秒时结束本次进程，退出码 1。显存采样峰值 1322 MiB。见 `local_camera_retry_launcher.json`、对应 `.log` 和 `local_camera/20261111T040945_193579Z/`。

第二次子进程被父启动器结束，因此其内部 JSON 保留 `capturing`，不能把它当作成功；应以父启动器的 `timeout` 为准。两次均未生成可验收 RGB PNG。事后核验本次两个 PID 均不存在，GPU 占用降回约 749 MiB。

没有观察到显存耗尽或设备丢失的明确证据，因此不能断言失败原因就是 4GB 显存。当前安装为较新的 Sim RC 和拆分后的 Lab API，也尚未验证与 LeIsaac 的版本兼容。租到 4090 后，应先按受支持版本组合复验最小相机，再导入机器人，不能直接把此次失败归因于硬件并跳过环境核验。

## 远端 GPU 使用规则

初查只有 GPU UUID `GPU-ff6331c7-ae4d-c456-f7ec-e01e01020d26` 连续空闲：17 MiB、0%，没有计算进程。这只是当时快照，不是资源预约。每次真正运行前仍须经 `scripts/gpu_guard.py` 连续采样和锁后复查；若出现其他计算进程，只结束本项目启动的子进程组。

首次真实 CUDA smoke 经该启动器重新取得三次空闲样本及锁后复查，运行于同一 UUID。PyTorch 2.9.0+cu128，CUDA runtime 12.8，只可见 1 张 GPU；FP32/BF16 结果均正确，PyTorch 峰值 allocated 11,141,120 bytes／reserved 25,165,824 bytes（不含全部 CUDA 上下文与驱动开销）。测试程序耗时 4.514 秒，启动器观测子进程 6.269 秒并正常退出。此结果只证明 CUDA 环境可运行，不证明模型前向、微调或任务成功。

SmolVLA 后续同样重新取得三次 17 MiB／0% 空闲样本并锁后复查，在该 UUID 完成严格加载公开模型权重和 1 次预测。加载 21.632 秒、预测 1.082 秒，启动器观测进程 31.552 秒后退出码 0。PyTorch 峰值 allocated 1,271,962,624 bytes／reserved 1,317,011,456 bytes（同样不含全部驱动开销）。输入为模型原生 6 维状态及三路 256×256 合成图像，输出 `[1,6]` 且全部有限。这个输出不符合 B601 的 7 维执行契约，也没有 B601 统计量与语义映射，不可直接送往机械臂或当作任务成功。

GR00T N1.7 的第二次受控测试也重新取得三次 17 MiB／0% 样本和锁后复查，25.085 秒后退出码 0。真实权重加载 15.872 秒，单次预测 1.876 秒；输出 EEF `[1,40,9]`、夹爪 `[1,40,1]`、关节 `[1,40,7]`，通过上游严格输入／输出校验、原生维度检查和有限数检查。PyTorch 峰值 allocated 6,467,034,112 bytes／reserved 6,530,531,328 bytes，不代表整个进程的总显存。输入是原生 DROID 的 17 维机器人状态及两相机各两帧合成图像，不能把其七关节输出用于六臂关节的 B601。

上述耗时均来自单次 smoke，不是经过预热和重复测量的性能基准，不能据此比较两个模型的任务能力或长期推理速度。

收尾资源检查见 `resources_final.json`：本轮四个 CUDA 测试 PID 均不存在，所选卡恢复 17 MiB／0%，没有计算进程。没有终止其他人的任务，没有启动训练。

## 模型访问条件

GR00T N1.7 的 Cosmos-Reason2-2B 依赖当前需要用户在 Hugging Face 接受条件，公开 API 为自动授权。用户完成网页同意和本机终端认证后，项目已成功下载受限配置及完整 Cosmos 推理文件，模型 SHA256 为 `fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede`；见 `cosmos_access_check.json`、`cosmos_download.json`。没有输出 token，服务器不保存该账号凭证。GR00T 与 Cosmos 权重均已到服务器，协调进程另行复算两片 GR00T 和全部 Cosmos 文件的 SHA256，全部匹配；见 `model_integrity_final.json`。

GR00T 首次运行在处理器加载阶段失败：Transformers 4.57.3 的 tokenizer 会对远程名称执行 Mistral 检查，从而在已有完整缓存时仍调用 HF model_info，被离线设置拒绝；见 `groot_model_smoke_attempt1.json`。修复采用独立 runtime view，只将派生配置中的两处 Cosmos model_name 指向明确本地路径。原 checkpoint 配置、统计量和权重保持不变，派生文件 diff 与 hash 见 `groot_runtime_view.json`。CPU 处理器离线加载通过后，第二次实际 GPU 前向通过；没有改上游源码或依赖版本来绕过检查。

网络核查发现服务器不能直连 HF 前端，但可以访问官方 `us.aws.cdn.hf.co`。本机 SDK 获取固定版本的临时 CDN 地址，仅以内存经 SSH stdin 提供给服务器下载，不将签名 URL 写入参数、日志或文件。公开 GR00T 权重不需要 HF token；受限 Cosmos 的账号认证只发生在本机。服务器下载后仍核对官方长度和 SHA256。SSH 窗口调优的两次 16MiB 探测没有观察到加速，因此未改全局 SSH 设置；见 `transfer_probe.json`。

## 恢复仿真后的顺序

1. 冻结受支持的 Sim／Lab／LeIsaac 组合，完成实际 RGB 出图及相机连续采集。
2. 检查 DM 资产关节、零位、限位、夹爪开合、碰撞与稳定性，再冻结数据契约中的资产映射与哈希。
3. 脚本专家完成真实接触抓放，开发场景 20 次中至少 18 次成功后，才生成正式示范。
4. 检查数据回放，再按 0／10／20／50 条示范做模型比较。不得用合成 smoke 输入或现有控制台假数据代替物理示范。

静态资产还暴露了需要后续核验的配置：两根手指没有 mimic；八个驱动均未写 stiffness/damping，不能直接当作已配置的位置伺服。手指线性速度上限疑似套用了角度换算。见 `docs/b601_asset.md`；保持厂商原资产不变，后续在任务层显式配置并实测。
