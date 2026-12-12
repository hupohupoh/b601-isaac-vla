# Checkpoint 保留清单

按同 run 内 eval_loss 最低选优。**同 run 内横向比较有效，跨 run 不可比**（数据集与验证集构成都不同，且 R1/R2 的 `max_eval_samples` 均为 144）。

## R1

| run | 保留 | eval_loss | 依据 |
|---|---|---|---|
| `smolvla_b601_real_train_20261127T005229Z_333108` | `checkpoints/005000/pretrained_model` | 0.1854 | 推理服务 18067 引用 |
| `pi05_b601_real_lora_train_20261127T052334Z_1552088` | `checkpoints/005000/pretrained_model` | 0.0650 | 推理服务 18066 引用（控制台已不注册） |
| `pi05_b601_real_full_train_20261201T154401Z_1479282`（276G） | `checkpoints/**001000**/pretrained_model` | **0.1042** | 该 run 最低（明显过拟合） |
| `pi05_b601_real_full_action_expert_train_20261202T070308Z_4170992`（137G） | **全部保留** | — | 用户决定，不清理 |

## R2

`pi05_b601_real_full_action_expert_1gpu_train_20261207T164200Z`（54G）—— **全部保留**，不清理。

其中 step 1500（0.0423）与 step 2500（0.0433）是示教台 18068 / 18069 正在用的两个。

## R3

**不清理**，两个 run 各 108G 全部原样保留。注意这两个 run 结果无效（见 [03-R3-A3B2C1.md](03-R3-A3B2C1.md)）。

## 可清理项

- `outputs/train/*_smoke_*`：冒烟产物
- 各 run 的 `training_state/`：优化器状态，仅续跑用，推理不需要
- 276G run 的 `pretrained_model/pytorch_model_fsdp_0/`（14.4G）：与 `model.safetensors`（16.6G）重复

## ⚠️ 路径硬编码

serve 脚本里 checkpoint 是**硬编码路径**。最省事方案是**保持原目录路径不动，只删其他 checkpoint 子目录**。若要改目录名，必须同步修改：

- `reports/smolvla_gpu3_trial_BLbx3ljh/serve.py`
- `reports/gpu4_vla_eval_20261127/serve_measured.py`
- `reports/real_pi05_full/serve_v3_00*.py`
- 示教仓库 `scripts/remote_vla_service.py`
