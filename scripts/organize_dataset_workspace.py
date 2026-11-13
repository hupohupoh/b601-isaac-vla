"""Group only task-owned artifacts, keeping original source bytes intact."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from process_datasets_30hz import read_json, write_json
from validate_datasets_30hz import sha256


def organize(root, project):
    root=root.resolve()
    if root.name!="B601_full_datasets_20261113":raise ValueError("Unexpected workspace")
    if not read_json(root/"final/b601_dataset_v1/checks/validation.json")["validated"]:
        raise ValueError("Final dataset must pass validation first")
    moves=[];removed=[];cache_bytes_removed=0
    def safe(path):
        path=path.resolve()
        if path==root or root not in path.parents:raise ValueError("Path outside owned data workspace")
        return path
    def move(source,target):
        source,target=safe(source),safe(target)
        if not source.exists():return
        if target.exists():raise FileExistsError(target)
        target.parent.mkdir(parents=True,exist_ok=True)
        source.rename(target)
        moves.append({"from":str(source),"to":str(target)})
    manifest=read_json(root/"download_manifest.json")
    # Remove only build-cache videos already present byte-for-byte in the final data.
    cache=root/".release_work/letterbox_source7"
    video_manifest=read_json(root/"final/b601_dataset_v1/checks/video_manifest.json")
    final_hashes={sha256(root/"final/b601_dataset_v1/dataset"/v["relative_path"])
                  for v in video_manifest if v["original_dataset_number"]==7 and v["letterboxed"]}
    for path in list(cache.rglob("*.mp4")):
        if sha256(path) not in final_hashes:raise ValueError("Cache is not identical to final data")
        cache_bytes_removed+=path.stat().st_size
        safe(path).unlink();removed.append(str(path))
    for path in sorted(cache.rglob("*"),key=lambda p:len(p.parts),reverse=True):
        if path.is_dir() and not any(path.iterdir()):safe(path).rmdir();removed.append(str(path))
    if cache.exists() and not any(cache.iterdir()):safe(cache).rmdir();removed.append(str(cache))
    for d in manifest:move(root/d["folder"],root/"archive/raw_datasets"/d["folder"])
    move(root/"download_manifest.json",root/"archive/raw_datasets/download_manifest.json")
    for name in ("processed_30hz_motor_angles_v1","processed_30hz_gripper_negative_v2","processed_30hz_action_directions_v3","gripper_upper_zero_sources_168"):
        move(root/name,root/"archive/intermediate_versions"/name)
    # Keep document assets together; original author README files stay inside raw sources.
    move(root/"task_label_review",root/"documents/task_labels")
    move(root/"gripper_command_research",root/"archive/source_research")
    for name in ("_tools","processing_cache"):
        move(root/name,root/"archive/runtime_support"/name)
    move(root/".release_work",root/"archive/build_work")
    move(root/"processing_debug",root/"archive/checks/processing_debug")
    for path in list(root.iterdir()):
        if not path.is_file():continue
        if path.suffix.lower()==".md":move(path,root/"documents/earlier_plans"/path.name)
        elif path.name=="gripper_definitions.jsonl":
            move(path,root/"archive/raw_datasets"/path.name)
        elif path.suffix.lower() in (".json",".jsonl",".csv",".png",".log"):
            if path.name=="gripper_gui.log" and path.stat().st_size==0:
                safe(path).unlink();removed.append(str(path))
            else:move(path,root/"archive/checks"/path.name)
        elif path.suffix.lower() in (".cmd",".py"):
            move(path,root/"tools/legacy"/path.name)
    for parent in (root/"archive/intermediate_versions",root/"archive/source_research"):
        for path in list(parent.rglob("*.md")):
            relative=path.relative_to(parent)
            move(path,root/"documents/processing_history"/parent.name/relative)
    # Store project processing notes as documents, without moving repository source.
    for name in ("dataset30hz.md","gripper-review-gui.md","gripper-negative-v2.md","arm-action-directions-v3.md","gripper-upper-zero.md","task-label-draft-v1.md"):
        path=project/"docs"/name
        if path.exists():
            target=root/"documents/processing_notes"/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
    for path in (project/"docs/superpowers/plans").glob("*.md"):
        if any(word in path.name for word in ("dataset","gripper","arm-action")):
            target=root/"documents/plans"/path.name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
    # Preserve useful historical viewer entry points with relocated input paths.
    for path in (root/"tools/legacy").glob("*.cmd"):
        text=path.read_text(encoding="ascii")
        for name in ("processed_30hz_action_directions_v3","processed_30hz_gripper_negative_v2"):
            text=text.replace(str(root/name),str(root/"archive/intermediate_versions"/name))
        text=text.replace(f'--root "{root}"',f'--root "{root / "archive/raw_datasets"}"')
        path.write_text(text,encoding="ascii")
    # Delete only explicitly empty failed stages/directories. Never recursively delete recordings.
    for path in sorted((root/"archive/build_work/sources_168_30hz").rglob("*"),key=lambda p:len(p.parts),reverse=True):
        if path.is_dir() and not any(path.iterdir()):safe(path).rmdir();removed.append(str(path))
    empty=root/"archive/build_work/sources_168_30hz"
    if empty.exists() and not any(empty.iterdir()):safe(empty).rmdir();removed.append(str(empty))
    empty=root/"processing_debug"
    if empty.exists() and not any(empty.iterdir()):safe(empty).rmdir();removed.append(str(empty))
    (root/"tools").mkdir(exist_ok=True)
    (root/"开始这里.txt").write_text("最终数据：final/b601_dataset_v1\n传服务器的单文件：transfer/b601_dataset_v1.tar\n使用说明及过程MD：documents\n原始数据、旧版本和测试证据：archive\n本机处理Python环境：processing_env（不打进服务器包）\n旧版查看工具：tools/legacy\n任务编号从1开始，沿用作者原文。8个来源等权，来源内任务等权。\n",encoding="utf-8")
    write_json(root/"documents/workspace_relocation.json",{"moves":moves,"removed_disposable_or_verified_cache_paths":removed,"redundant_cache_bytes_removed":cache_bytes_removed,"original_raw_bytes_unchanged":True,"historical_absolute_paths":"Some old reports retain capture-time paths. Runtime release paths are portable and relative."})
    print("WORKSPACE_ORGANIZED",len(moves),"moves",len(removed),"verified cache/empty artifacts removed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--project",type=Path,required=True)
    a=p.parse_args();organize(a.root,a.project)
