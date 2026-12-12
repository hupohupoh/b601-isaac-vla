# 1号与2号抓放任务联合训练判断

结论：这是一组合理的联合训练候选；2号更适合作为可复现仿真场景。但当前共用7维动作接口、目标部署DM的入口不应直接无条件拼接开训。

总计150段110347帧。沿用固定划分：135段99791帧训练，15段10556帧验证，不重分旧验证示范。保留两句原任务文本：紫盒入白盘、蓝方块入白盒，建议先两个来源各50%采样并分来源报告验证指标。保持已有SmolVLA/ACT数据、入口、权重与训练产物不变。

2号协议提供6cm泡沫方块、A3垫42×29.7cm、9点网格和0/45度朝向、目标容器尺寸/位置等，显著减少场景猜测；协议实际位于作者GitHub仓库，不是HF数据仓库同路径。相机型号与腕部30度挂架仍不足以确定完整内外参。

2号是RS加装PX6D和W2L工具，实测末端工具长约24cm，当前DM夹爪不同。作者数据为raw-reference的profile08坐标，reference/controller/model在私有rig仓库，公开代码不含完整映射。现有整理只统一夹爪方向，2号前六轴保留作者坐标。已处理数据中1号J2/J3主要负，2号主要正；仅凭范围不能确定翻转哪些轴或零偏，不能直接取负冒充标定。

下一步核对profile08到DM的符号/零偏/夹爪定义，或明确采用有硬件条件的多形态方案。先用2号示范验证独立场景重放，再将联合模型在两场景分别评测。不能把1号旧紫盒场景直接套到2号、也不能将作者RS实机结果当作本DM方案保证。

技术检查不依赖选几个来源：π0.5完整预训练权重SHA256已确认、CPU严格加载和LoRA处理器检查通过；输入读取0/4/8worker基线已测，但GPU前后向与正式训练尚未开始。GPU占用为0的启动条件尚未稳定满足；同时联合数据的动作映射仍未验收，所以不继续单任务正式开训。

来源：https://huggingface.co/datasets/bowenszhu/rebot-b601-t1-pick-place ，https://github.com/bowenszhu/rebot-il-vla-benchmark/blob/main/protocols/t1_protocol.json ，https://github.com/bowenszhu/rebot-il-vla-benchmark/blob/main/rebot_bench/rig.py 。
