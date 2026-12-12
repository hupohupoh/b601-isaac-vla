# B601-DM VLA 训练与实验工程（主索引）

本仓库为 **B601-DM 机械臂 VLA 训练与评估项目**（服务器 `wmh:/data/user/wangminghang/sirui_pj/b601_isaac_vla`）。  
为方便人类查阅与 Agent 协作，根目录下**仅保留本主 `README.md`**，其余全部 Markdown 文档与静态日志已按阅读对象清晰归档至 `human_docs/` 与 `agent_docs/`。

---

## 目录结构总览

```text
b601_isaac_vla/
├── README.md                              # 【唯一根目录主文档】项目总览与文档结构导航
│
├── human_docs/                            # 【给人看的文档】重要训练指南、设计方案与测试报告
│   ├── real_training_guide.md             # ★ 实机 720P 98段数据集上传、SmolVLA全量与PI0.5 LoRA训练指南
│   ├── server-training-v1.md              # ★ 服务器训练流程与检查点用法说明（v1）
│   ├── pi05-lora-single-running.md        # ★ PI0.5 LoRA 实测显存与运行说明
│   ├── pi05-lora-training-plan.md         #   PI0.5 LoRA 训练计划
│   ├── dataset-release-v1.md              #   公开/仿真数据集 v1 规格说明
│   ├── approved_proposal.md               #   项目立项总预案
│   ├── b601_mujoco_eval_plan.md           #   MuJoCo 闭环评估方案
│   ├── purple-single-training.md          #   单任务训练对照说明
│   └── reports/                           #   各轮实验结果与视频评估报告（测试报告/说明.md）
│
├── agent_docs/                            # 【给 Agent 看的文档与日志】规则边界、环境规格、工程计划与运行日志
│   ├── AGENTS.md                          # ★ Agent 操作边界与仓库规范
│   ├── execution_overrides.md             # ★ 执行补充规则与 GPU 调度约束
│   ├── vla_environment.md                 #   独立 Python / CUDA 训练环境记录
│   ├── model_storage.md                   #   本地/服务器权重存储与校验位置
│   ├── specs/                             #   资产、相机、坐标系、动作契约等工程规格文档
│   ├── plans/                             #   历史分步执行计划（原 docs/superpowers/plans）
│   └── logs/                              #   Agent 交接记录、P0 状态、硬件/修改过程日志 MD
│
├── scripts/                               # 数据转换、上传同步、GPU 守卫、训练与评估脚本
├── sh/                                    # 一键 check / smoke / train / status 启动脚本
├── src/                                   # `b601_vla` 核心校验与工具模块
├── tests/                                 # CPU / 转换 / 守卫单元测试（`python -m unittest discover -s tests -v`）
├── assets/                                # URDF/网格资产（保留资产包内原始 README）
├── portable_release_assets/               # 数据集打包内置模板（保留模板 README）
├── reports/                               # 程序自动产出的 JSON 检查/训练计划/采样指标
└── logs/                                  # （服务器端）训练运行时实时产生的守卫与训练 .log
```

---

## 快速入口

- **实机 720P 训练（当前主线）**：直接阅读 [`human_docs/real_training_guide.md`](human_docs/real_training_guide.md)
- **查看实验评估报告**：查看 [`human_docs/reports/`](human_docs/reports/)
- **Agent 开发与规范约定**：先阅读 [`agent_docs/AGENTS.md`](agent_docs/AGENTS.md) 与 [`agent_docs/execution_overrides.md`](agent_docs/execution_overrides.md)

## 本地与服务器测试验证

```powershell
# 本地全量单测
python -m unittest discover -s tests -v
```

```bash
# 服务器端预检与状态查询（ssh wmh）
cd /data/user/wangminghang/sirui_pj/b601_isaac_vla
bash sh/b601_real_smolvla.sh check && bash sh/b601_real_smolvla.sh status
bash sh/b601_real_pi05_lora.sh check && bash sh/b601_real_pi05_lora.sh status
```
