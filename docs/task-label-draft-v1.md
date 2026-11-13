# B601 任务文本标签：AI 草案 v1

这是待比较的草案，不修改任何数据集原标签，不代表选择了训练来源。覆盖现有 8 个来源的 27 种任务、631 段示范；2/10 号不在范围内。

## 通用形式

推荐用简短、明确的指令句：**动作＋目标物体＋目标位置/最终状态**。只有区分任务所需时才加入颜色、来源位置或先后条件。这是推荐写法，不是必须照搬的固定语法。

- 抓放：将【对象】放进/放到【目标】。
- 堆叠：将【颜色 A】方块叠放到【颜色 B】方块上。
- 分类：将【对象 A】放到【目标 A】，将【对象 B】放到【目标 B】。
- 折叠/击打：直接写动作和对象，按需要说明最终目标。

模型读的是指令文字；task_index 只是关联这段文字的索引。第一版保持一段完整示范对应一个总任务指令，各帧关联该任务，不逐帧描述夹爪动作。不要把多步任务中的单个子动作标签直接覆盖整段示范。

## 标注规则

1. 描述希望完成的任务，不写视频解说、不写“成功完成”等结果评价。
2. 用具体对象和目标，避免“做任务”“整理一下”“放那里”。
3. 同一含义使用一致词汇；5 号的浅蓝/深蓝及上下顺序必须分别保留。
4. 不凭空增加孔位编号、左右位置、折叠次数、尺寸、机器人型号等约束。
5. 下面中英文是两个候选版本，最终统一选一种输入口径；不默认拼接，也不声称必须英文。
6. 我核对了原任务表/说明，并抽看每个来源第 0 段示范的 5 个外部视角画面。这不是逐段视频复核，不能据此保证每一段成功或与标签完全一致。

## 我的草案（全部任务）

5 号保留已有 20 种有序颜色组合；每一行使用原 task_index，不重新编号。示范编号从 0 开始。

| 标签编号（数据集.task_index） | 中文候选 | 英文候选 | 对应示范编号 | 你的版本 |
|---|---|---|---|---|
| 1.0 | 将紫色盒子放到白色盘子里。 | Pick up the purple box and place it in the white plate. | 共 100 段，详见 JSON |  |
| 3.0 | 将蓝色方块放进白色盒子。 | Pick up the blue cube and place it in the white box. | 共 50 段，详见 JSON |  |
| 4.0 | 将灰色托盘里的黑色圆片放到红色盘子，白色圆片放到蓝色盘子。 | Sort the disks from the gray tray: place black disks on the red plate and white disks on the blue plate. | 共 35 段，详见 JSON |  |
| 5.0 | 将浅蓝色方块叠放到绿色方块上。 | Stack the light blue block on top of the green block. | 0, 34, 48 |  |
| 5.1 | 将浅蓝色方块叠放到黄色方块上。 | Stack the light blue block on top of the yellow block. | 1, 2, 3, 25, 47 |  |
| 5.2 | 将深蓝色方块叠放到浅蓝色方块上。 | Stack the dark blue block on top of the light blue block. | 4, 5, 46 |  |
| 5.3 | 将深蓝色方块叠放到绿色方块上。 | Stack the dark blue block on top of the green block. | 6, 32, 45 |  |
| 5.4 | 将红色方块叠放到浅蓝色方块上。 | Stack the red block on top of the light blue block. | 7, 58, 59 |  |
| 5.5 | 将红色方块叠放到深蓝色方块上。 | Stack the red block on top of the dark blue block. | 8, 9, 10, 44 |  |
| 5.6 | 将红色方块叠放到绿色方块上。 | Stack the red block on top of the green block. | 11, 12, 30, 31, 43 |  |
| 5.7 | 将红色方块叠放到黄色方块上。 | Stack the red block on top of the yellow block. | 13, 20, 22, 42 |  |
| 5.8 | 将绿色方块叠放到浅蓝色方块上。 | Stack the green block on top of the light blue block. | 14, 15, 41 |  |
| 5.9 | 将绿色方块叠放到深蓝色方块上。 | Stack the green block on top of the dark blue block. | 16, 57 |  |
| 5.10 | 将绿色方块叠放到黄色方块上。 | Stack the green block on top of the yellow block. | 17, 18, 24, 40 |  |
| 5.11 | 将黄色方块叠放到深蓝色方块上。 | Stack the yellow block on top of the dark blue block. | 19, 56 |  |
| 5.12 | 将浅蓝色方块叠放到深蓝色方块上。 | Stack the light blue block on top of the dark blue block. | 21, 55 |  |
| 5.13 | 将深蓝色方块叠放到黄色方块上。 | Stack the dark blue block on top of the yellow block. | 23, 54 |  |
| 5.14 | 将黄色方块叠放到红色方块上。 | Stack the yellow block on top of the red block. | 26, 36, 37, 38, 39 |  |
| 5.15 | 将绿色方块叠放到红色方块上。 | Stack the green block on top of the red block. | 27, 53 |  |
| 5.16 | 将浅蓝色方块叠放到红色方块上。 | Stack the light blue block on top of the red block. | 28, 52 |  |
| 5.17 | 将深蓝色方块叠放到红色方块上。 | Stack the dark blue block on top of the red block. | 29, 51 |  |
| 5.18 | 将黄色方块叠放到绿色方块上。 | Stack the yellow block on top of the green block. | 33, 50 |  |
| 5.19 | 将黄色方块叠放到浅蓝色方块上。 | Stack the yellow block on top of the light blue block. | 35, 49 |  |
| 6.0 | 将试管插入试管架。 | Pick up the test tube and insert it into the test tube rack. | 共 101 段，详见 JSON |  |
| 7.0 | 折叠毛巾。 | Fold the towel. | 共 100 段，详见 JSON |  |
| 8.0 | 将 inReach2 物体放到定位夹具中。 | Pick up the inReach2 object and place it in the jig. | 共 60 段，详见 JSON |  |
| 9.0 | 将对方击来的红色圆盘击回去。 | Hit the incoming red puck back toward the opponent. | 共 125 段，详见 JSON |  |

## 需要对比的重点

- 1/3：盘子与盒子要区分；颜色按画面。
- 4：保留黑→红、白→蓝的完整分类规则，不能统一成没有目标的“抓放圆片”。若以后拆分子任务，需要同时切分对应示范区间。
- 5：不能把 20 种方向合并成“堆方块”，A 在 B 上与 B 在 A 上是不同任务。
- 6：原文只有“整理试管”；抽看的第 0 段实际将试管插入架孔，因此拟为“将试管插入试管架”。其他示范若目标不同应另写，不编造具体孔位。
- 7：保留“折叠毛巾”，不添加“一次对折/对折两次”等尚未确认的要求。
- 8：保留来源专名 inReach2；指向定位夹具，不改写成普通盒子。物品中文名可以由你最终确定。
- 9：保留击回圆盘的任务，不改成抓取放置；是否参与第一阶段由你选择。

比较时先判断“动作、对象、目标、约束”是否相同，再讨论用词。意思相同的两句话不用因为字面不同而判定某一方错误。

## 对照依据

原始 tasks.parquet 和 README 保持原样。对应来源、固定下载版本、原始指令、每项示范列表都保留在同目录的 `AI文本标签草案_v1.json`。抽样画面为 `contact_1.jpg` 与 `contact_6.jpg`。

SmolVLA 官方也采用简短、以动作开头的任务描述；这不等于存在统一的强制句长或标签标准：[官方任务标注说明](https://huggingface.co/blog/smolvla#improving-task-annotations)。
