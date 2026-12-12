# π0.5 紫盒放白盘独立实验准备

2026-11-15。只准备，不开训；保留SmolVLA和ACT入口、环境、日志和检查点。

## 数据与配置

同一来源Harshmuriki/rebot_pick_place_wrist_v3：100段66740帧；保留90段60354帧训练、10段6386帧验证；固定160验证帧，任务文本原样。使用单任务训练集精确计算state/action q01/q99，π0.5默认QUANTILES归一化。双相机、7维绝对关节角、30Hz、动作块50；不启用相对动作转换，第三相机使用empty_cameras=1。

拟从lerobot/pi05_base微调，BF16、gradient_checkpointing，冻结开关为false；上限5000优化步，batch先设1，正式每500步保存/验证，学习率用π0.5默认2.5e-5，warmup500、decay覆盖本轮预算。100步试训时warmup需相应缩短。batch1与已有batch8并非等样本预算，不能把相同步数当作严格公平的模型排名。GPU显存需求尚未实测，先以≥60GB空闲的80GB卡进行单步/试训验收；不保证全参数训练能装下，不会自动修改其他环境或启用不同方案。

## 隔离文件

- scripts/train_b601_pi05_purple.py：独立数据/策略入口，复用原训练循环，独立pi05_b601_purple_运行名前缀。
- scripts/fetch_b601_pi05_assets.py：单独下载模型与tokenizer到models/pi05_*，记录Hub提交号，不下载到C盘，不启动训练。
- sh/b601_pi05_purple.sh：check/fetch/smoke/train，独立reports/pi05_purple指针、独立锁，训练前要求试训通过。
- 模型加载使用显式safetensors读取、官方转换和strict=True，不采用当前兼容加载器的静默随机权重回退。

## 已检查与未检查

服务器现有LeRobot可导入PI05配置、模型与处理器，未升级/改动SmolVLA或ACT正在使用的环境。CPU数据/时序/相机/划分检查已通过。服务器缺少π0.5权重和PaliGemma tokenizer，访问huggingface.co连接超时，访问资格尚未确认；所以模型加载、前后向、显存与100步试训均未验证，**尚不具备已验证可开训的条件**。CPU检查报告中ready_for_training为false，不能将cpu_check_passed误认为模型验收。

PaliGemma tokenizer需要同意google/paligemma-3b-pt-224许可；账户授权不等同于服务器网络可达。已有本任务数据含q01/q99，无需覆盖原数据集stats.json。

## 后续命令（尚未启动）

```bash
cd ~/sirui_pj/b601_isaac_vla
bash sh/b601_pi05_purple.sh check
# 网络与账号访问恢复后，下载独立资产：
bash sh/b601_pi05_purple.sh fetch
# 模型资产完整后，确认GPU空闲并设置完整UUID，先做试训：
export B601_PI05_GPU_UUID=GPU-实际完整UUID
bash sh/b601_pi05_purple.sh smoke
# 检查试训、验证和检查点后才运行正式训练：
bash sh/b601_pi05_purple.sh train
```

来源：[LeRobot π0.5官方文档](https://huggingface.co/docs/lerobot/pi05)，[模型](https://huggingface.co/lerobot/pi05_base)，[PaliGemma tokenizer许可](https://huggingface.co/google/paligemma-3b-pt-224)。
