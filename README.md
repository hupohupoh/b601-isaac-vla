# B601-DM 实机 VLA 训练工程

用**实机示教数据**训练 B601-DM 机械臂的 VLA 策略。

- 服务器：`wmh:/data/user/wangminghang/sirui_pj/b601_isaac_vla`
- 示教台（数据采集与推理客户端）：`hupohupoh/rebot-b601-console`
- 主线分支：`main`

> 历史探索路线（Isaac 仿真、网络公开数据集 v1、紫盒单任务、Cosmos/GR00T、MuJoCo 评估、数据集清洗分支）**全部已归档**到 `docs/archive/`，不在主线内。归档前的原始布局见 `archive/exploration` 分支。

---

## 主线三轮

| 轮次 | 数据集 | 采集 | 任务 | 规模 | 状态 |
|---|---|---|---|---|---|
| R1 | `b601_real_v1` → `v2` | 2026-11-26 | A1–C3（9） | 98 ep / 13,770 帧 | ✅ 完成 |
| R2 | `b601_real_v3` | 2026-12-07 | 仅 B2 | 37 ep / 16,800 帧 | ✅ 完成，**示教台在用** |
| R3 | `b601_real_v4` | 2026-12-07 起 | A3 / B2 / C1 | 92 ep / 32,218 帧 | ⚠️ 结果无效（A/B 曲线完全相同） |

→ 从 [docs/mainline/00-训练流程总览.md](docs/mainline/00-训练流程总览.md) 读起。

---

## 目录结构

```text
b601_isaac_vla/
├── README.md                  # 本文件，主索引
├── AGENTS.md                  # Agent 操作边界与仓库规范
│
├── docs/
│   ├── mainline/              # ★ 主线：流程总览与三轮记录
│   ├── specs/                 # 仍有效的规格：环境、权重存储、执行约定、30Hz、执行器参数
│   └── archive/               # 已归档的探索路线
│       ├── isaac-sim/         # Isaac 资产、相机、HPC RGB smoke
│       ├── public-data-v1/    # 网络公开数据集 v1
│       ├── dataset-cleaning/  # 8 条数据集清洗分支的规格
│       ├── purple-single/     # 紫盒单任务实验
│       ├── cosmos-groot/      # Cosmos / GR00T 调研
│       ├── mujoco-eval/       # MuJoCo 闭环评估
│       ├── plans/             # 历史分步执行计划
│       ├── logs/              # P0 状态、交接与过程日志
│       └── reports/           # 各轮实验对比报告
│
├── scripts/                   # 训练、转换、同步、守卫、推理服务脚本（保持平铺，见下）
├── sh/                        # 一键 check / smoke / train / status 启动脚本
├── src/b601_vla/              # 核心校验与工具模块
├── tests/                     # 单元测试
├── configs/                   # 训练配置
├── portable_release_assets/   # 数据集打包模板
│
├── datasets/                  # gitignore；real_v1..v4 + raw + archives
├── models/                    # gitignore；pi05_base 等
├── outputs/                   # gitignore；训练产物
├── reports/                   # 程序自动产出的 JSON 检查/训练计划/采样指标
├── logs/                      # gitignore；训练运行时守卫与训练 .log
├── environments/              # gitignore；独立 Python 环境
├── cache/  sources/           # gitignore
└── assets/                    # URDF / 网格资产
```

---

## ⚠️ scripts/ 必须保持平铺

主线训练器建立在早期脚本之上，是一条六层 import 栈：

```text
train_b601_v1.py  →  train_b601_purple.py  →  train_b601_pi05_purple.py
  →  train_b601_pi05_lora.py  →  train_b601_real_pi05_lora.py
       ├─ train_b601_real_pi05_full.py    ← 实机全量，主线入口
       └─ train_b601_real_smolvla.py      ← 实机 SmolVLA
```

这些脚本依赖同目录平铺导入。**只有真正无人引用的脚本才移入 `scripts/archive/`。**

---

## 常用命令

```bash
# 单元测试
python -m unittest discover -s tests -v

# 服务器预检与状态
bash sh/b601_real_pi05_full.sh check
bash sh/b601_real_pi05_full.sh status
bash sh/b601_real_pi05_lora.sh check
bash sh/b601_real_smolvla.sh check
```

## 快速入口

- [训练流程总览](docs/mainline/00-训练流程总览.md) — 标准流程与脚本对照
- [R1 · A1–C3](docs/mainline/01-R1-A1C3.md)
- [R2 · B2](docs/mainline/02-R2-B2.md) — 示教台当前在用
- [R3 · A3/B2/C1](docs/mainline/03-R3-A3B2C1.md) — 含无效结果说明
- [Checkpoint 保留清单](docs/mainline/04-checkpoint保留清单.md)
- [磁盘与归档说明](docs/mainline/05-磁盘与归档说明.md)
- [实机训练操作指南](docs/mainline/实机训练操作指南.md)
- [Agent 规范](AGENTS.md) · [执行约定与 GPU 调度](docs/specs/执行约定与GPU调度.md)
