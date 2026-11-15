# π0.5 单来源LoRA正式训练

仅1号Harshmuriki/rebot_pick_place_wrist_v3：90段60354帧训练，10段6386帧验证，160固定验证帧。2号未混入。沿用训练集单独统计与q01/q99、七维绝对角度、30Hz、external/wrist、50动作块。

配置：从已校验pi05_base开始，LeRobot默认PI05 LoRA目标（动作专家q/v及动作/时间投影），rank16/alpha16，可训练参数1352704；BF16和梯度检查点，batch8、梯度累积1，上限5000步，每500步验证/保存。不是对整个VLM各层加LoRA。独立环境pi05-lora-py312，PEFT0.21.3，只读复用既有固定依赖，不升级ACT/SmolVLA环境。

## 实测验收

读取基线batch4、24批相同抽样：0worker稳定均值1.0036s，4worker0.2491s，8worker0.1214s。所有抽样批的数值、文本、掩码，以及每批首个样本的双相机图像一致。正式读取8进程、预取2、persistent_workers、pin_memory，spawn。没有改变图片或任务标签来提速。

20步GPU试训正常结束：loss0.273、梯度范数0.060、验证0.2820。稳定阶段data_s0.007、prep_s0.004、updt_s1.441、step_s1.454；首批worker启动耗时不代表稳定吞吐。日志峰值显存11.46GB（日志口径），本进程采样显存12852MiB≈12.55GiB，SM采样75–85%；采样不能当长期平均或承诺。

保存80个适配器张量，数值有限且LoRA B非零；在严格加载的CPU基座上重新装载，全部适配器张量与保存值精确一致，保存的处理器也成功加载。详见reports/pi05_lora_smoke_accepted.json。

相比OpenPI README所列LoRA>22.5GB/全量>70GB，这套默认目标、实现和batch的实测值较低；官方数字不是所有实现的统一下限，也不是本机全量微调实测。多任务主要改变数据分布和总训练预算，不按任务数线性增加单步显存。当前不启动全量，也不训练2号。

## 正式任务

运行名：pi05_b601_purple_lora_train_20261115T075029Z_2002597
输出：outputs/train/同名目录，独立于SmolVLA和ACT。正式任务从基座重新开始，不接续20步试训适配器。
启动时选择低负载卡；用户后续明确允许低于5%共享启动，Pi05专用guard用<=4%的整数采样阈值，默认仍0，不改原gpu_guard。按利用率优先、显存占用其次选择，显存额度100%，运行中不因其他任务出现而中断，不停止/修改其他项目。

```bash
cd ~/sirui_pj/b601_isaac_vla
tail -n 40 -F "$(cat reports/pi05_lora/train_latest_log.txt)"
```

单任务LoRA训练通过不等于仿真或真机抓放成功。后续验证需要结合真实留出示范和已校验的执行环境。

正式任务已核实约50/5000步、GPU2，最新日志loss0.307、梯度范数0.065、data_s0.007、updt_s1.213、step_s1.226；本进程采样SM97%、显存12852MiB。该采样只反映当时状态，不是全程平均。运行指针与状态见reports/pi05_lora_active_training.json。
