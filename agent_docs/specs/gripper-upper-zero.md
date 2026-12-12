# 1/6/8 号夹爪正值归零

用户指定：夹爪超过 0 的数值直接置 0。仅对原本使用负向夹爪记录的 1/6/8 号源执行 `J7 = min(J7, 0)`，同时处理 observation.state 和 action；负值保持原值。不乘 6，不设置 −270 的下限，不改变其余六轴。

独立副本：`D:/B601_full_datasets_20261113/gripper_upper_zero_sources_168`。原始数据及 v1/v2/v3 均保留。副本保持来源原有帧率、单位和视频，仅更新受影响的夹爪统计；它不是新增的 30 Hz 训练导出，也没有确认来源零位。

−270 的来源是 [Seeed 官方 DM 驱动参考版本的 joint_limits](https://github.com/Seeed-Projects/lerobot-robot-seeed-b601/blob/0da1a1a5575905d77823227003ffee7672059780/lerobot_robot_seeed_b601/config_seeed_b601_dm_follower.py#L25-L36)，其中夹爪默认软件限位为 `(-270.0, 0.0)`。这是该版本驱动的默认配置，不是所有 B601 数据、所有采集配置都必须遵循的硬件范围。应根据各来源与用户实机配置判断，不能以此自动裁掉 −278.4、−310 等负值。

脚本逐文件检查所有原始文件哈希不变、输出中非变动文件哈希一致；逐行按位核对仅正夹爪归零，并保留其他关节统计。处理计数记录在目录内的 `processing_results.json`。

```powershell
python scripts/clamp_source_gripper_zero.py --raw-root D:\B601_full_datasets_20261113 --output D:\B601_full_datasets_20261113\gripper_upper_zero_sources_168_reproduction
```
