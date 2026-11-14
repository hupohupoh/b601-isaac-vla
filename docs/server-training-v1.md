# B601数据服务器验收与训练用法

本次数据包含8个来源、27条原作者任务、631段示范、749,606帧，统一30Hz、七维电机角度和external/wrist双相机。第一版8来源等权，来源内部任务等权。固定训练集554段/670,341帧，验证集77段/79,265帧。

## 遇到的问题与处理

上传后的10,940,784,640字节tar通过原始SHA256校验，解包后的171个清单文件逐项SHA256通过（整个tar包含172个文件，含校验清单自身）。数据已放入项目datasets目录，上传包归档，不在sirui_pj根目录堆放。

原P0 SmolVLA环境只具备推理依赖，缺少datasets/pyarrow/pandas/av。其Hub2.4与datasets4.8不相容，因此保留原环境，另建独立`environments/smolvla-train-py312`。新环境保留Torch2.9.0+cu128、Transformers5.22.2、LeRobot0.7.1固定源码，采用Hub1.31.0、datasets4.8.0、fsspec2026.2.0及PyAV15.1.0；96个包通过兼容检查。

原模型接口为6维状态/动作和3路相机，本次明确替换成7维和2路相机，保留内部32维投影；严格加载完整本地权重，并创建使用训练集统计和本地分词器的新预处理/后处理器。不是宽松加载或沿用六维归一化。

普通原生训练命令不会自动启用本项目权重。项目入口在官方训练循环的四处接入固定划分、加权训练DataLoader、严格模型加载、新处理器；优化器、AMP、评估和检查点保存仍由官方循环负责。验证每来源固定取20帧，共160帧，避免20种堆叠标签主导验证指标。

## 已完成的实际检查

- 服务器离线读取数据通过，训练/验证不混入。
- 服务器原生DataLoader接入通过：训练使用WeightedRandomSampler，验证160帧、每来源20帧，数据块为4×50×7。
- 空闲A800在GPU守护下完成真实数据一批前向/反向检查：严格权重加载成功，loss约0.66948、梯度范数约23.186均有限，显存峰值约1.46GB。**该检查优化器更新次数为0，不代表训练收敛或物理抓放成功。**
- 100步端到端试训已通过：运行名`smolvla_b601_v1_smoke_20261114T014914Z_665693`，守护返回passed/0，用时154秒。最后训练日志loss=0.514，固定160帧验证eval_loss=0.4535；检查点、七维配置、双相机配置和归一化处理器已保存并核查。
- 5000步首轮已根据用户后续“复查仍为0%就全显存训练”的指示重启，当前运行名`smolvla_b601_v1_train_20261114T015637Z_1042714`，batch8，每500步验证与保存。原`015302Z_815890`任务由项目停止入口主动结束以取消15%显存限制，其aborted/signal15不是训练报错。此处仅记录启动，最终结果应以当前次守护报告和日志为准；损失不等于抓放成功率。

## 文件位置

服务器项目：`/data/user/wangminghang/sirui_pj/b601_isaac_vla`

- 解包数据和配套配置：`datasets/b601_dataset_v1/`；真正的LeRobot数据根为其`dataset/`子目录。
- 上传包与校验：`datasets/archives/b601_dataset_v1.tar`、同名`.sha256`。
- Python检查/训练入口：`scripts/`。
- Shell使用入口：`sh/b601_v1.sh`。
- 检查报告：`reports/dataset_v1_*.json`与`reports/training_plans/`。
- 训练日志：`logs/`；训练产物：`outputs/train/<run-name>/`。

没有改动sirui_pj内leaphand、right_5000或其他项目的脚本和进程。

## 使用指令

SSH登录后：

```bash
cd /data/user/wangminghang/sirui_pj/b601_isaac_vla

# 1. CPU数据、权重、时序及配置预检，不加载大模型或启动训练
bash sh/b601_v1.sh check

# 2. 100步试训：batch4，每100步验证并保存；最长30分钟
bash sh/b601_v1.sh smoke

# 3. 查看最近试训/训练守护结果
bash sh/b601_v1.sh status
```

根据用户2026-11-14的明确授权，`smoke`和`train`允许在已有驻留进程的卡上启动：整卡利用率须连续采样为0%，空余显存至少24GiB。按UUID限制运行。随后用户授权使用全显存，入口已将PyTorch显存比例改为1.0，取消原15%人为限制；只按需分配可用显存，不强行占满，不释放其他进程的显存。batch仍为8，训练配置保持一致。新计算进程出现，或原驻留进程SM利用率连续3次超过5%，只停止本次自己的训练。该守护不能保证零资源竞争，也不是独占调度。

可用`B601_GPU_UUID=GPU-实际UUID bash sh/b601_v1.sh train`指定候选卡；仍会重新采样，不能绕过启动检查。本次试训和正式首轮均选择0号A800，UUID为`GPU-dcc14f60-792f-6662-b6bc-50a53482d881`。

运行中的试训日志：

```bash
tail -F "$(cat reports/b601_v1_smoke_latest_log.txt)"
```

最近一次smoke的守护报告为`status: passed`后，启动5000步首轮：

```bash
bash sh/b601_v1.sh train
tail -F "$(cat reports/b601_v1_train_latest_log.txt)"
```

5000步首轮为batch8，每500步验证和保存，最长8小时。它从基础模型重新开始；100步只验收完整链路，不接着试训权重继续。5000步是首轮实验预算，不是已验证的最优训练长度；应根据试训吞吐和后续验证结果调整。

退出`tail`不停止后台训练。停止自己最近一次任务：

```bash
bash sh/b601_v1.sh stop-smoke
# 或
bash sh/b601_v1.sh stop-train
```

停止入口核对进程所有者、项目路径和该次报告路径，拒绝对复用PID或其他项目发信号。已完成的检查点保留。本版入口暂不提供续训恢复或多GPU；不要将它当作精确恢复采样位置的resume训练器。

需要调整步数/batch时，编辑sh入口对应参数，或在同样GPU守护下调用`train_b601_v1.py`；不要跳过GPU守护直接指定某个一直使用的卡号。

模型检查点、预处理器、后处理器和优化器状态由原生训练器保存在`outputs/train/<run-name>/checkpoints/`；这些还不是物理抓取成功率报告。
