# archive/exploration

本分支是**探索内容的快照**，用于保留过期探索路线的原始文档布局。

- 创建时间：2026-12-12
- 基点：main 分支的 docs 重组提交 37aff20
- 用途：main 上会把 agent_docs/ 与 human_docs/ 二次分流为主线（docs/mainline、docs/specs）与归档（docs/archive）。本分支保留**分流前**的原始布局，便于追溯探索过程。

## 包含的过期探索路线

| 路线 | 文档 |
|---|---|
| Isaac Sim 资产与相机 | agent_docs/specs/b601_asset.md、local_isaac.md、rgb_smoke.md |
| 网络公开数据集 v1 | agent_docs/plans/2026-11-13-dataset-release-v1.md、human_docs/dataset-release-v1.md |
| 紫盒单任务 | agent_docs/specs/act-purple-control.md、pi05-purple-preparation.md、human_docs/purple-single-training.md |
| Cosmos / GR00T | agent_docs/specs/cosmos_access.md |
| MuJoCo 闭环评估 | agent_docs/specs/mujoco-task1-evaluation.md、human_docs/b601_mujoco_eval_plan.md |
| 数据集清洗路线（8 条分支） | agent_docs/plans/*、agent_docs/specs/{dataset30hz,gripper-negative-v2,gripper-upper-zero,arm-action-directions-v3,gripper-review-gui,task-label-draft-v1}.md |

## 不在本分支的内容

三轮实机主线（A1–C3 / B2 / A3-B2-C1）的数据集、训练脚本与 checkpoint 不在此分支，见 main。
