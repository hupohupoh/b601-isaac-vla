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
- 尚未启动100步试训或5000步正式首轮。当前结论：可以进入100步端到端试训；其成功后再进入5000步首轮实验。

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

`smoke`自动选择持续空闲、无现有计算进程的GPU，按UUID限制运行并在后台保留守护。若没有符合条件的卡，命令直接拒绝启动，不会占用其他人的任务。另一个计算进程出现时只停止本次自己的训练子进程。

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
