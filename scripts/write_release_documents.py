"""Write the user-facing release guide from actual catalog/split metadata."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
from process_datasets_30hz import read_json


def write_docs(root,project,raw_root):
    summary=read_json(root/"checks/build_summary.json")
    tasks=read_json(root/"configs/tasks.json");sources=read_json(root/"configs/sources.json")
    docs=root/"documents";docs.mkdir(exist_ok=True)
    # Main descriptive document follows the user's requested order exactly:
    # overview -> encountered issues/process -> each source and its own changes.
    manifest=read_json(raw_root/"download_manifest.json")
    descriptors={d['number']:d for d in manifest}
    descriptions={1:'抓取桌面上的紫色盒子，放到白色盘子里。',3:'抓取蓝色方块，放入白色盒子；来源说明包含不同起始点及朝向。',4:'从灰色托盘取圆片，按黑色到红盘、白色到蓝盘的规则分类。',5:'抓取指定颜色的方块并堆在另一颜色方块上。5种颜色形成20种有序组合，原标签分别保留。',6:'抓取试管并放入试管架。原作者标签为较笼统的“Organize test tube”，本版保留原文。',7:'操作毛巾完成折叠，属于柔性物体任务。',8:'抓取名为inreach2的物体，放到指定定位夹具（jig）中。',9:'操作球桌击球器，将对方击来的红色圆盘击回去，属于动态击打任务。'}
    hardware={1:'DM（源metadata声明seeed_b601_dm_follower）',3:'RS（作者说明）；带力/触觉指尖，但本数据未包含对应传感器流',4:'RS（源metadata声明）',5:'RS右臂（作者说明）',6:'DM（源metadata声明）',7:'DM（源robot_config声明）',8:'源metadata仅声明rebot_b601_follower；电机版本未明确',9:'DM（源metadata声明）'}
    source_changes={
      1:['15→30Hz：视频保持前一源帧，动作零阶保持，实测关节线性插值；转换后66,740帧。','发现原视频包含未纳入示范的时间空段和尾部额外画面；保留源视频from/to偏移，不把视频时间直接当成连续数据行号。','以度作为操作假设转换为弧度；夹爪正值归零，负值保留，不乘6。','相机wrist_image→external、overhead_image→wrist，按抽样画面确认角色；640×360画面补边到640×480。'],
      3:['原30Hz保持；作者明确的弧度单位保持。','夹爪正向角按已确认约定转为负向；其余六轴保持，不重复套RS默认方向。','scene→external、wrist→wrist；画面尺寸640×480保持，视频文件复制。'],
      4:['原30Hz保持；度转换为弧度。','夹爪实测转负向；记录的夹爪控制输入转负向并乘6，未在−270处裁剪，保留约−278.4°的请求目标。','action J3/J4/J5乘−1，修正本来源指令与反馈方向差异；实测六轴不变。','side→external、wrist→wrist；640×480视频保持。'],
      5:['25→30Hz：按时间保持前一画面及指令，实测关节线性插值；35,185→42,222帧，时长不变。','度转换为弧度；夹爪改负方向，不再乘6，保留约−310.12°请求目标及更低的实测记录。','六个机械臂关节方向保持；main→external、wrist→wrist。','20条颜色组合指令保持，不用统一的“堆方块”覆盖。'],
      6:['原30Hz保持；以度作为操作假设转换成弧度。','夹爪正值归零，负值保留，不乘6；side→external、front→wrist。','原episode34的frame106→107夹爪反馈跳变约197.37°，两帧指令均−270°。记录定位并原样保留，不插值、不平滑、不自动unwrap。'],
      7:['原30Hz保持；原state含7位置+7力矩+7速度，最终模型输入只取前7个位置，原完整记录保留在本机原始归档。','度转换为弧度；夹爪已处于负向电机角尺度，不重复乘6；沿用v3的非正夹爪约定。','zed_left→external，wrist_cam→wrist；统一保持比例补边到640×480；zed_right不进入最终双相机输入，原始流仍保留在本机归档。','机械臂六轴保持，不重复应用DM主从方向系数。'],
      8:['原30Hz保持；以度作为操作假设转换成弧度。','夹爪正值归零规则已检查，本来源没有正值，因此数值不因此改变；不乘6。','cam_front→external、cam_wrist→wrist，保留原640×480画面；不改动原标签中的物体专名。'],
      9:['原30Hz保持；度转换成弧度。','夹爪实测转非正方向；夹爪记录输入转负向并乘6，保留请求值。','action J1/J2/J6乘−1，修正来源内部指令与反馈方向；实测六轴不变。','side→external、front→wrist；原中文击球任务标签保持，不改写成抓放任务。']}
    raw_infos={s['source_id']:read_json(raw_root/descriptors[s['original_dataset_number']]['folder']/'meta/info.json') for s in sources}
    raw_total=sum(i['total_frames'] for i in raw_infos.values())
    main=['# B601公开数据集整理与处理记录：最终版v1','',
      '## 一、整套数据集简介','',
      f'本版汇总Hugging Face上8个B601机械臂数据来源，包含抓取放置、圆片分类、方块堆叠、试管整理、毛巾折叠及击球等任务。下载版本共631段示范、{raw_total:,}帧，原采集帧率有15、25和30Hz。最终保留全部示范，整理为{summary["frames"]:,}帧、30Hz、双相机、七维电机角度的单一LeRobot v3数据集。任务文字沿用作者原文，27条具体任务重新编号为1—27。','',
      '整套数据同时包含DM与RS机械臂。根据用户决定，接受两者机械尺寸差异，并采用官方零位作为共同项目假设；这不是重新实测了所有采集现场的标定。第一版8个来源等权，来源内部任务等权。','',
      '## 二、遇到的问题与统一处理','',
      '| 问题 | 本版处理 |','|---|---|',
      '| 原始帧率不同 | 统一30Hz；画面与指令保持前值，实测角度线性插值；30Hz原记录不做时间插值。 |',
      '| 度/弧度及来源定义不完全一致 | 统一弧度；1/6/8号的度单位属于操作假设，保留其定义证据不足的说明。 |',
      '| 夹爪正负方向和输入倍率不同 | 按来源处理：正向改负向；原4/9输入×6；原1/6/8仅正值归零。保留电机角，不变成0—1开度。 |',
      '| 两来源部分动作关节与反馈反向 | 仅原4号action J3/J4/J5、原9号action J1/J2/J6乘−1，不重复处理其他来源。 |',
      '| 相机名字、数量和画面尺寸不同 | 统一external和wrist两路，必要时保持比例补边到640×480。 |',
      '| 原1号视频含数据未保留区间 | 保留源视频时间偏移，避免画面与数值错位。 |',
      '| 任务编号分散、部分文字存储列名不同 | 提取作者原任务文本；统一公开task_id为1—27，内部task_index为0—26。 |',
      '| 原6号一次夹爪反馈突跳 | 保留原记录并定位标注，不伪造平滑或unwrap修复。 |',
      '| 帧数量差异可能使某来源主导训练 | 显式提供来源→任务→帧的分层采样器；8来源各12.5%，原5号20项各0.625%。 |',
      '| 验证集泄漏到训练或归一化 | 整段示范划分，训练统计只用训练集；提供独立读取/采样工具。 |','',
      '下文“原编号”指前期使用的1/3/4/5/6/7/8/9；“新来源编号”为最终版的1—8。原始数据未覆盖，全部处理在独立副本完成。−270°只来自某版本DM驱动的默认软件限位，不作为所有数据的统一裁剪下限。','',
      '## 三、各数据集来源、基本信息与具体处理','']
    for source in sources:
        sid=source['source_id'];n=source['original_dataset_number'];info=raw_infos[sid]
        original_tasks=[t for t in tasks if t['source_id']==sid]
        duration=info['total_frames']/info['fps']/60
        main += [f'### {sid}. {source["repo_id"]}（原{n}号）','',
          '**来源与任务简介**','',
          f'- 来源：[Hugging Face数据集](https://huggingface.co/datasets/{source["repo_id"]})；下载固定版本：`{source["source_sha"]}`。',
          f'- 机械臂：{hardware[n]}。',f'- 任务：{descriptions[n]}',
          f'- 原始规模：{source["episodes"]}段示范，{info["total_frames"]:,}帧，{info["fps"]}Hz，数值记录时长约{duration:.2f}分钟（不含未纳入示范的视频空段）。',
          f'- 任务数量：{len(original_tasks)}；最终任务编号：'+', '.join(str(t['task_id']) for t in original_tasks)+'。',
          f'- 整理后规模：{source["frames"]:,}帧，30Hz，external＋wrist两路640×480画面。','']
        if len(original_tasks)==1:main += ['作者原标签：'+original_tasks[0]['task'],'']
        else:main += ['作者原标签示例：'+original_tasks[0]['task']+'。全部20条原标签见《任务编号与权重》。','']
        main += ['**本来源经过的处理**','']+[f'{i}. {line}' for i,line in enumerate(source_changes[n],1)]+['',
          '此外，重新映射全局示范/帧索引与任务编号，更新数值统计，并纳入统一的训练/验证划分；作者任务文本不改。','']
    main += ['## 四、验证与文件位置','',
      '数值按原始记录与逐帧时间映射重建核对；任务逐条与下载版本核对；视频尺寸、帧率、区间偏移及官方LeRobot读取检查记录位于checks/。检查结果不等于模型抓放成功率。','',
      '任务原文和编号：documents/任务编号与权重.md；服务器解包、依赖、划分、统计和训练接法：documents/使用说明.md、documents/training_loader.md。完整来源版本及帧映射在provenance/。历史MD集中在documents/processing_history，不应把旧阶段的跳过结论当作最终版范围。','']
    (docs/"数据集说明与处理记录.md").write_text('\n'.join(main),encoding='utf-8')
    guide=f'''# B601 数据最终版 v1

共 {summary['sources']} 个来源、{summary['tasks']} 条原作者任务、{summary['episodes']} 段示范、{summary['frames']:,} 帧。

## 编号和权重

任务编号 task_id 从1到27；来源编号 source_id 从1到8。旧编号1/3/4/5/6/7/8/9与新编号的对应关系在 configs/sources.json。
LeRobot 内部 task_index 从0到26，与 task_id = task_index + 1 一一对应。这是官方读取接口的索引要求，不是漏掉了第一个任务。

第一版8个来源的采样概率各12.5%，各来源内部任务等权，再在任务内均匀采样帧。原5号对应新来源4，原有20条颜色组合分别保留，每条约占全部训练采样的0.625%。不是让27个任务各占1/27，也不是每一帧同权。
修改 configs/sampling.json 中的 source_weights 或 task_weights 即可调整相对权重，默认全部1。
**必须将 training/release_dataset.py 返回的 sampler 接入 DataLoader，权重才会生效。原生 LeRobot 训练命令不会自动读取本项目的权重JSON。**

## 数据定义

- 单一 LeRobot v3 数据集位于 dataset/，无需重新合并8个目录。
- 30Hz，7维 observation.state 和 action，以弧度储存，夹爪仍是电机角度，不归一成0~1。
- 关节字段统一为joint_1.pos至joint_6.pos及gripper.pos，保持每个来源位置字段的原索引顺序；来源原关节名与取位索引记录在provenance/sources.json。
- 视频统一640×480，两路：observation.images.external 和 observation.images.wrist。保留比例补黑边，不拉伸。原7号使用左外部视角；右外部相机仍保留在本机原始数据归档中。
- 15/25→30：视频与指令保持该时间点之前最近的源帧/指令；实测关节角线性插值。不会生成新视觉信息，也不改变播放速度。原1号保留原视频中的空段偏移，确保示范画面与数值对应。
- 原3/4/5/7/9沿用已验证v3：夹爪负方向，原4/9动作夹爪×6；原4 action J3/J4/J5反向，原9 action J1/J2/J6反向，不重复处理。
- 原1/6/8不乘6，夹爪正数直接归零，负值保留。所有来源均不在−270处额外裁剪。
- 原作者文本保持原样；草案重写版本没有应用。

## 训练/验证和统计

随机种子42，按任务分层、整段示范划分：训练 {summary['train_episodes']} 段、验证 {summary['val_episodes']} 段。每任务至少保留1段训练与1段验证；5号部分任务只有2段，因此该任务会分成1段训练和1段验证。避免同一段视频的相邻帧同时出现在训练与验证中。
configs/splits.json 是实际划分。dataset/meta/stats.json 是完整数据的描述统计；training/train_stats.json 只用训练示范计算，便携读取函数会覆盖 meta.stats 为训练统计，避免验证数据参与归一化。
图像均值/方差根据每示范已有采样统计及其count汇总；未改画面的视频沿用作者图像统计，原作者的采样密度可能不同。重采样或补边的视频按每30输出帧取1帧、像素stride4重新估计。图像统计属于采样估计，夹爪/关节统计覆盖全部对应数值帧。

## 服务器使用

1. 将 b601_dataset_v1.tar 和对应 .sha256 传到服务器。
2. 在包所在目录运行 `sha256sum -c b601_dataset_v1.tar.sha256`。
3. 运行 `tar -xf b601_dataset_v1.tar`，得到 b601_dataset_v1/。
4. 使用服务器独立Python3.12或以上环境安装 training/requirements-release.txt（已测工具栈为LeRobot0.7.0及dataset extra）；PyTorch请按服务器环境另行选择适配版本，包内不含Windows环境或CUDA轮子。数据本身是LeRobot v3格式；已有其他版本训练环境需另做接口兼容检查。
5. 运行 `python b601_dataset_v1/training/check_release.py b601_dataset_v1 --reader-samples 2`。该命令仅离线CPU读取检查，不启动训练。
6. 按 documents/training_loader.md 将便携读取函数和sampler接入训练。模型输入使用state、两路图像、原任务文本，监督目标为action；task_id/source_id等为溯源标量，不加入关节输入。

具体模型训练启动器、服务器环境安装和GPU选择不属于本次打包操作，本次没有启动训练。

## 接受的项目假设与保留记录

- 按用户意见，采用官方零位作为各来源的共同项目假设，接受DM/RS机械尺寸差异；没有对各采集现场重新测量零位。
- 原1/6/8将角度作为度处理，再转换成弧度，是基于数值和兼容驱动的操作假设；采集时驱动版本没有完整记录。
- 原6号episode34、frame106→107有一次夹爪实测约197.37°跳变，而指令保持−270°。保留原始30Hz记录，不平滑、不unwrap、不伪造修复；可通过source_id/source_episode_index定位。
- 部分夹爪角度低于−270是保留记录，不是被强制拉回默认软件限位。以后实机执行需使用实机自身配置。
- 标签与示范成功率没有逐段人工复核，本次数据完整性验证不等于模型任务成功率。

## 目录

- dataset/：训练数据与视频。
- configs/：任务、来源、权重、划分。
- training/：便携读取/采样与服务器读取检查。
- provenance/：来源版本、转换记录、逐帧源时间映射。
- checks/：完整校验结果、视频编码和尺寸记录。
- documents/：说明、原作者可获得的数据卡、过程文档。
- SHA256SUMS.json：包内文件逐个SHA256。运行缓存放在包外，不参与传输。

包中运行路径全部相对定位，不依赖本机D盘路径。tar用于合成一个大文件；视频和Parquet原本已压缩，未再用高强度压缩消耗时间。
'''
    (docs/"使用说明.md").write_text(guide,encoding="utf-8")
    catalog=['# 任务编号与原作者标签','','所有task_id从1起；原作者句子不改。来源等权，来源内部任务等权。','','| 新任务编号 | 新来源 | 旧数据集编号 | 原task_index | 原作者文本 | 示范数 | 默认总采样概率 |','|---|---|---|---|---|---|---|']
    for task in tasks:
        count=sum(t['source_id']==task['source_id'] for t in tasks)
        catalog.append(f"| {task['task_id']} | {task['source_id']} | {task['original_dataset_number']} | {task['original_task_index']} | {task['task']} | {len(task['episodes'])} | {100/8/count:g}% |")
    (docs/"任务编号与权重.md").write_text('\n'.join(catalog)+'\n',encoding="utf-8")
    (root/"开始这里.txt").write_text("请先阅读 documents/数据集说明与处理记录.md；再看 documents/使用说明.md 和 documents/任务编号与权重.md。\n服务器检查：python training/check_release.py . --reader-samples 2\n8来源等权，来源内任务等权；须接入便携sampler才生效。\n",encoding="utf-8")
    assets=project/"portable_release_assets"
    (root/"training").mkdir(exist_ok=True)
    for path in (assets/"training").glob("*.py"):shutil.copy2(path,root/"training"/path.name)
    shutil.copy2(assets/"training/README.md",docs/"training_loader.md")
    shutil.copy2(assets/"training/requirements-release.txt",root/"training/requirements-release.txt")
    manifest=read_json(raw_root/"download_manifest.json")
    for source in sources:
        desc=next(d for d in manifest if d['number']==source['original_dataset_number'])
        for name in ("README.md","LICENSE","LICENSE.txt","LICENSE.md"):
            original=raw_root/desc['folder']/name
            if original.exists():
                dest=docs/f"original_source_cards/source-{source['source_id']:02d}"/name
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,dest)
    print("DOCUMENTS_WRITTEN",len(tasks),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("release","project","raw-root"):p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args();write_docs(a.release,a.project,a.raw_root)
