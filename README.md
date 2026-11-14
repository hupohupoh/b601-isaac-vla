# B601-DM Isaac VLA

公开B601数据最终版v1已生成：8个来源、27条原作者任务、631段示范、749,606帧，统一30Hz及双相机。任务从1编号，按来源等权、来源内任务等权；训练尚未启动。数据说明见 [`docs/dataset-release-v1.md`](docs/dataset-release-v1.md)，本机传输包为 `D:\B601_full_datasets_20261113\transfer\b601_dataset_v1.tar`。便携读取与采样工具在 `portable_release_assets/training/`，校验结果在 `reports/dataset_release_v1_*.json`。

服务器上传、独立训练环境、七维严格权重加载、真实数据前后向及原生DataLoader接入已验收。使用 `bash sh/b601_v1.sh check`、`smoke`、`train`、`status`；先100步试训通过，再5000步首轮，正式训练尚未启动。完整命令与服务器路径见 [`docs/server-training-v1.md`](docs/server-training-v1.md)。

状态：A800上的SmolVLA与GR00T N1.7基础前向已验证，DM资产静态检查已完成；本机Isaac相机未通过，等待租卡后继续。当前没有B601物理抓放、适配后策略或训练结果。

- 本地：Windows，现有Isaac Sim/Lab；先测试RTX3050 Laptop 4GB。
- 远端：`/data/user/wangminghang/sirui_pj/b601_isaac_vla`，独立VLA环境，GPU通过UUID空闲检查后才运行。
- 本机大权重实际存储：`D:\sirui_pj\b601_isaac_vla\models`；工程中的 `models` 是指向该目录的 junction。后续大权重和其下载临时文件均写 D 盘；认证缓存仍是项目内的小型受保护目录。
- 原始审核预案：`docs/approved_proposal.md`。
- 执行补充：`docs/execution_overrides.md`。
- 环境报告与验证输出：`reports/`。
- 当前实测状态：[`reports/P0_status.md`](reports/P0_status.md)。本机两轮最小相机测试未通过，按用户要求停止继续运行 Isaac，等待租用显卡后复验；独立 VLA 环境与资产准备继续。
- 学校 Slurm 平台也已实测：现有 Sim 6.0.0-rc.59 被宿主 550.54.14 驱动兼容检查拦住，12 次 RGB 均为空；见 [`reports/hpc/school_hpc_test.md`](reports/hpc/school_hpc_test.md)。

## CPU验证

```powershell
python -m unittest discover -s tests -v
```

## GPU任务边界

所有远端GPU smoke经`scripts/gpu_guard.py`运行。它检查多次低使用率、低显存及无计算进程，使用UUID限制子进程，并在外来计算进程出现时停止本项目子进程。不会终止或改动其他人的任务。

锁仅约束本项目启动器，不能阻止外部用户调度GPU。首次P0模型测试不做长时间训练。

本机Isaac命令与结果见`docs/local_isaac.md`；VLA环境见`docs/vla_environment.md`（由对应Agent完成后提供）。
