# B601-DM 实机 720P VLA 训练操作指南（重要子文档）

## 1. 数据集上传与 720P LeRobot v3 转换

从本地切分好的 98 条多格位子任务数据集（`F:\rebot_segmented_work\episodes`，原生 `1280x720` @ 30 FPS、`front`/`wrist` 双摄、7 维状态与 `next state[:6] + gripper_target` 动作）一键同步至服务器 `wmh`（`/data/user/wangminghang/sirui_pj/b601_isaac_vla`）：

```powershell
python scripts/sync_real_episodes_to_wmh.py ^
  --episodes-root F:\rebot_segmented_work\episodes ^
  --dataset-name b601_real_v1 ^
  --archive-path F:\rebot_segmented_work\b601_real_v1_raw.tar ^
  --reuse-archive
```

- 转换保持原生 `1280x720` 分辨率（`--video-width 0 --video-height 0`）。
- 按 `source_demo_id` 分组划分 `train`（80 条 / 11,175 帧）与 `validation`（18 条 / 2,595 帧），杜绝同源录像泄漏，9 个目标格位 `A1~C3` 等权采样。

## 2. 服务器训练指令（SmolVLA 全量微调 & PI0.5 LoRA）

登录 `ssh wmh` 后进入 `/data/user/wangminghang/sirui_pj/b601_isaac_vla`：

### SmolVLA 全量微调（实测峰值显存 ~7.6 GB / `nvidia-smi` ~9.0 GiB -> 占 1 张卡）

```bash
bash sh/b601_real_smolvla.sh check
bash sh/b601_real_smolvla.sh smoke
bash sh/b601_real_smolvla.sh train
bash sh/b601_real_smolvla.sh status
```

### PI0.5 LoRA 微调（实测峰值显存 ~11.5 GB / `nvidia-smi` ~12.6 GiB -> 占 1 张卡）

```bash
bash sh/b601_real_pi05_lora.sh check
bash sh/b601_real_pi05_lora.sh smoke
bash sh/b601_real_pi05_lora.sh train
bash sh/b601_real_pi05_lora.sh status
```

## 3. GPU 调度与不中断原则

- 仅在启动前按预估峰值显存（`< 80 GiB` 选 1 张卡，`> 80 GiB` 选 2 张卡）选择剩余显存充足的 GPU 并绑定 `CUDA_VISIBLE_DEVICES=<UUID>`。
- 允许与已有进程共享显卡（只要剩余可用显存满足预估峰值 + 余量），**运行过程中不因其他用户作业进入显卡而停止自己的训练**，也绝不操作或终止他人的进程。
