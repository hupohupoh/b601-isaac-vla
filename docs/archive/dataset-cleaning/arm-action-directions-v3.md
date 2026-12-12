# B601 动作关节方向修正（v3）

数据位置：`D:/B601_full_datasets_20261113/processed_30hz_action_directions_v3`。

## 本轮处理

| 数据集编号 | 反向字段 | 计算方法 |
|---|---|---|
| 4：adrfm/sort_b601_simple_filtered（RS） | action 的 J3、J4、J5 | 原有带符号角度乘 −1 |
| 9：userresu2026/b601-dm-icehockey-v1（DM） | action 的 J1、J2、J6 | 原有带符号角度乘 −1 |
| 3、5、7 | 无 | 保持 v2 |

本轮不对机械臂关节取绝对值。所有 observation.state、夹爪、时间、摄像头、视频、任务文本保持 v2。4/9 的 action 全局统计和各示范统计已重新计算。

原始数据、v1、v2 均保留。当前共有 3/4/5/7/9 五个已处理来源，370 段示范、564,453 帧、75 个视频文件；统一为 30 Hz、弧度储存。GUI 仍以度展示。

`D:/B601_full_datasets_20261113/查看夹爪.cmd` 和 `查看修正后夹爪.cmd` 已指向 v3；旧窗口需要关闭后重新打开。`查看v2夹爪.cmd` 和 `查看原始夹爪.cmd` 用于比较。

## 依据与边界

Seeed 官方驱动参考版本 `0da1a1a5575905d77823227003ffee7672059780` 的 RS 前六轴方向为 `[1,1,-1,-1,-1,1]`，DM 为 `[-1,-1,1,1,1,-1]`。结合全记录 action/state 比较，只有 4/9 需要本轮修正。3/5/7 的记录已经同向，不能再次套用这些方向。

参考：[RS 配置](https://github.com/Seeed-Projects/lerobot-robot-seeed-b601/blob/0da1a1a5575905d77823227003ffee7672059780/lerobot_robot_seeed_b601/config_seeed_b601_rs_follower.py)、[DM 配置](https://github.com/Seeed-Projects/lerobot-robot-seeed-b601/blob/0da1a1a5575905d77823227003ffee7672059780/lerobot_robot_seeed_b601/config_seeed_b601_dm_follower.py)。它们是支持判断的公开驱动版本，不代表已经拿到了每个来源实际采集时的代码版本。

这次解决的是来源内部的“控制输入方向与电机反馈方向相反”。它不证明各来源的电机零位、机械轴方向与用户 DM 真机已经完全一致，不能把本轮系数直接当作通用 RS 到 DM 的物理坐标转换。

## 验证

- 72 项 CPU 测试通过。
- 所有 564,453 帧与原始数据及时间映射核对通过。
- LeRobot 0.7.0 对全部 370 段示范的首尾共读取 740 次，检查视频与 50×7 动作块。
- v2/v3 逐列与文件核对通过：所有非 action 列完全一致；全部 action 数值逐比特符合指定反向；夹爪逐比特一致；非动作统计不变；全部示范动作统计正确。
- 五个来源的 GUI 均成功读取两个视频、首中尾帧及角度，显示 30 Hz。

完整验证结果在新数据目录的 `validation_results.json`、`v2_comparison.json`、`gui_checks.json`。

## 尚未解决的事项

1. **跨来源的物理坐标与真机零位。** 目前只修好了来源内部动作方向。若混合 RS、DM 来源训练并最终控制用户 DM，需要核对相同物理姿态是否对应相同关节值，不能仅凭名字相同认定一致。采集配置未记录完整的来源尤其无法只靠现有文件确定零位偏移。
2. **夹爪实际限位。** 4 号请求指令最低约 −278.4°；5 号请求指令最低约 −310.12°、实测最低约 −313.38°。依照用户要求保留角度且未额外裁剪。它们是否符合用户 DM 的闭合零位和最大张开角度，还需实际配置或测量；未确认前不宜直接当作同一套真机目标值。
3. **1/6/8 号仍跳过。** 原始数据保留，角度单位或采集定义证据不足。如果不选用这些来源，此项不影响其余来源的处理。
4. **任务文本与训练来源由用户确定。** 本轮没有改标签、选择任务或启动训练。选定来源后，训练/验证集按示范划分、仅用训练集计算归一化统计、设定采样权重及短训练检查由工程侧继续完成。

因此，当前不能说只剩文本和选数据：跨来源零位与用户 DM 的实际夹爪限位也需要确认。可先基于证据更完整的同一来源做离线训练验证，混合来源及真机控制前再完成坐标核对。

## 复现

在新的输出目录执行：

```powershell
python scripts/revise_arm_directions.py --baseline D:\B601_full_datasets_20261113\processed_30hz_gripper_negative_v2 --output D:\B601_full_datasets_20261113\processed_30hz_action_directions_reproduction
python scripts/verify_arm_revision.py --baseline D:\B601_full_datasets_20261113\processed_30hz_gripper_negative_v2 --output D:\B601_full_datasets_20261113\processed_30hz_action_directions_reproduction
python scripts/validate_datasets_30hz.py --output D:\B601_full_datasets_20261113\processed_30hz_action_directions_reproduction
```

参数配置：`configs/datasets_action_directions_v3.json`；每个数据源的 `processing/source_contract.json` 记录精确反向轴和上一版输入，拒绝重复反向。
