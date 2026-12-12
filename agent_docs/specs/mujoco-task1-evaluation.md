# B601 Task 1 闭环测试使用说明

本轮只测试“紫盒放白盘”，叠方块按用户后续指示暂缓。场景为DM结构，任务取自公开真机数据。它是近似重建，尚未完成相机标定、夹爪传动曲线及接触参数的真机辨识。

## 场景检查与处理

原`scene_task1.xml`及前序示范脚本完整保留，新增`scene_task1_eval.xml`。原回放的固定17个2ms子步实际是29.41Hz；新环境按累计目标时间步进，30步对应1秒，量化误差最多一个2ms子步。原示范在旧脚本可通过，但对精确时序及浮点精度敏感，不能从一条回放推断100%成功率。

测试副本修正外部相机方向/视野、过曝和实心蓝色“盘沿”，保留白色盘底并用32段胶囊形成真正的圆环。使用implicitfast积分器；夹爪伺服从kp3000/kv100/200N改为kp500/kv10/5N，降低刚性挤压。参数是工程近似，不是厂家实测。仍保留高摩擦接触垫、原电机角度、线性角度到滑块位移近似及重力补偿。

进一步核对来源1的原视频后，新增默认`scene_task1_eval_dataset.xml`与`camera_profile='dataset'`：两路按640×360渲染，上下各补60像素黑边。外部相机按首帧盒子/盘子中心作粗略投影对齐，不能当作真实标定。原满幅版本仍可通过`camera_profile='full'`复现。两种版本的物理参数一致。

`validate_task1_physics.py`用已知物体坐标的IK脚本检查接触条件。其成功只表示场景允许完成任务，不属于VLA结果，也不是示范回放。原始示范时序尚未通过新场景严格复现，视觉域差异仍会干扰学习策略。

## 闭环协议

- `B601MuJoCoEnv.reset(seed)`返回`(observation,info)`；`step(action)`返回`(observation,reward,terminated,truncated,info)`。
- 观察为实际七维电机角度和两路640×480 RGB uint8；不提供物体坐标或示范动作给模型。
- 只在reset用示范Episode 0首帧初始化关节，其后完全由模型决策。
- 模型返回50×7绝对电机角度，逐步执行50帧后获取新观测，控制30Hz，每回合最多600步/20仿真秒。
- 同步仿真等待网络推理，结果不代表真机实时性能。
- 基础模型采用与训练一致的七维、双相机接口及训练集统计；微调模型加载检查点自带处理器。
- 比较base、004000、005000；相同seed0～19，物体XY每轴±5mm扰动，模型噪声种子随每回合重置。
- 记录几何抬升、稳定释放、位置、动作裁剪次数、关节跟踪误差、穿透及双路视频。仅超过高度阈值不等于抓起。
- `audit_task1_rollouts.py`无需模型重放保存的动作，额外核验盒子抬高3cm时双指持续接触至少0.2秒，并验证重放终点与原记录一致。严格成功要求曾稳定夹持、最终整个盒体投影位于盘内、盘面高度匹配、盒体静止且脱离夹爪至少1秒。
- 首轮v1冻结时的原生success仅为几何判据，60回合均为false；审计额外确认60回合无持续夹持且重放误差为0。当前默认环境和v2已直接将持续夹持纳入success，另有“未抓持的盒子即使已在盘内也不能成功”的回归测试。
- 出现较大穿透的轨迹须单独标注，不能当作可靠接触物理结果；本轮是工程诊断，不能证明或否定真机微调效果。

## 本机命令

先在PowerShell进入工作树：

```powershell
cd D:\sirui_pj\b601_isaac_vla\worktrees\dataset30hz
```

物理脚本检查（本机，不调用模型）：

```powershell
& 'D:\B601_full_datasets_20261113\processing_env\Scripts\python.exe' scripts\validate_task1_physics.py --seeds 0 1 2
```

若服务器推理服务仍在运行，在单独的PowerShell窗口建立隧道（本轮服务最长1小时，到期需重新检查GPU后启动）：

```powershell
ssh -N -L 127.0.0.1:18065:127.0.0.1:18065 -i "$env:USERPROFILE\.ssh\24_wangminghang" -o IdentitiesOnly=yes wangminghang@10.100.100.24
```

另一个PowerShell窗口运行测试（请更换输出目录，避免覆盖已完成结果）：

```powershell
& 'D:\B601_full_datasets_20261113\processing_env\Scripts\python.exe' scripts\eval_task1_closed_loop.py --models base 004000 005000 --seeds 0 1 2 --out reports\task1_new_run
& 'D:\B601_full_datasets_20261113\processing_env\Scripts\python.exe' scripts\audit_task1_rollouts.py --root reports\task1_new_run
```

服务器入口`serve_smolvla_eval.py`仅监听127.0.0.1，由SSH隧道访问。只加载本地模型、执行推理，不更新权重。启动前须重查GPU4的UUID/负载，通过`gpu_guard.py`限定单卡及最长运行时间。不得直接按历史卡号假定空闲。

## 结果位置

`reports/task1_scene_review/`保存场景检查、物理脚本视频与原重放诊断；`reports/task1_closed_loop_v1/`保存本轮三模型逐回合JSON、原始动作/实际关节状态、双视角视频、汇总及抓持审计。
