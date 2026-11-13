"""Build a portable single LeRobot dataset from approved source revisions."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from process_datasets_30hz import (read_json, write_json, read_tables, numeric_table,
    feature_stats, probe, recompute_video_stats)
from validate_datasets_30hz import sha256

ORDER = [1, 3, 4, 5, 6, 7, 8, 9]
CAMERAS = ["observation.images.external", "observation.images.wrist"]


def aggregate_image_stats(rows, key):
    counts = np.array([r[f"stats/{key}/count"][0] for r in rows], dtype=float)
    means = np.array([r[f"stats/{key}/mean"] for r in rows])
    stds = np.array([r[f"stats/{key}/std"] for r in rows])
    weights = counts.reshape((-1, 1, 1, 1)) / counts.sum()
    mean = (weights * means).sum(axis=0)
    variance = (weights * (stds**2 + (means - mean)**2)).sum(axis=0)
    return {"min": np.min([r[f"stats/{key}/min"] for r in rows], axis=0).tolist(),
        "max": np.max([r[f"stats/{key}/max"] for r in rows], axis=0).tolist(),
        "mean": mean.tolist(), "std": np.sqrt(np.maximum(variance, 0)).tolist(),
        "count": [int(counts.sum())]}


def materialize_video(item):
    src, dest = Path(item["source_path"]), Path(item["destination"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    before = probe(src)
    resize = (before["width"], before["height"]) != (640, 480)
    cached = Path(item["cache_path"]) if item.get("cache_path") else None
    if resize and cached and cached.exists():
        cached_probe=probe(cached)
        assert int(cached_probe["nb_frames"])==int(before["nb_frames"])
        assert (cached_probe["width"],cached_probe["height"])==(640,480)
        shutil.copy2(cached,dest)
    elif resize:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "2",
            "-i", str(src), "-filter_threads", "1", "-vf",
            "scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2:black,setsar=1",
            "-fps_mode", "passthrough", "-c:v", "libx264", "-threads", "2",
            "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p", "-an",
            "-movflags", "+faststart", "-y", str(dest)], check=True, timeout=3600)
    else:
        shutil.copy2(src, dest)
    after = probe(dest)
    assert after["r_frame_rate"] == "30/1"
    assert int(after["nb_frames"]) == int(before["nb_frames"])
    assert (after["width"], after["height"]) == (640, 480)
    if not resize:
        assert sha256(src) == sha256(dest)
    print("RELEASE_VIDEO", dest.name, item["camera"], "letterbox" if resize else "copy", flush=True)
    return {k: v for k, v in item.items() if k not in ("source_path", "destination", "cache_path")} | {
        "letterboxed": resize, "source_width": before["width"], "source_height": before["height"],
        "output_frames": int(after["nb_frames"]), "output_probe": after}


def build(args):
    if args.output.exists():
        raise FileExistsError("Use a new release root")
    args.output.mkdir(parents=True)
    dataset = args.output / "dataset"
    descriptors = {d["number"]: d for d in read_json(args.raw_root / "download_manifest.json")}
    tasks, sources, episodes, tables, provenance, video_jobs = [], [], [], [], [], []
    video_counter = dict.fromkeys(CAMERAS, 0)
    global_offset = 0
    for sid, old_number in enumerate(ORDER, 1):
        desc = descriptors[old_number]
        base = (args.remaining if old_number in (1, 6, 8) else args.baseline) / desc["folder"]
        info = read_json(base / "meta/info.json")
        assert info["fps"] == 30
        contract = read_json(base / "processing/source_contract.json")
        table = read_tables((base / "data").rglob("*.parquet"))
        old = table.to_pandas().sort_values("index").reset_index(drop=True)
        old_episodes = sorted(read_tables((base / "meta/episodes").rglob("*.parquet")).to_pylist(), key=lambda r:r["episode_index"])
        local_tasks = sorted(pq.read_table(base / "meta/tasks.parquet").to_pylist(), key=lambda r:r["task_index"])
        task_map = {}
        for original_task in local_tasks:
            tid = len(tasks) + 1
            task_map[int(original_task["task_index"])] = tid - 1
            tasks.append({"task_id": tid, "task_index": tid-1,
                "task": original_task.get("task", original_task.get("__index_level_0__")),
                "source_id": sid, "original_dataset_number": old_number,
                "original_task_index": int(original_task["task_index"]), "repo_id":desc["repo_id"],
                "source_sha":desc["sha"]})
        local_states = np.stack(old["observation.state"]).astype(np.float32)
        local_actions = np.stack(old.action).astype(np.float32)
        positive_counts = {}
        if old_number in (1, 6, 8):
            for key, values in [("state",local_states),("action",local_actions)]:
                mask = values[:, -1] > 0
                positive_counts[key] = int(mask.sum())
                values[mask, -1] = 0
        ep_map = {row["episode_index"]:len(episodes)+i for i,row in enumerate(old_episodes)}
        mapped_task = old.task_index.map(task_map).to_numpy(dtype=np.int64)
        cols = {"observation.state":local_states,"action":local_actions,
            "timestamp":old.timestamp.to_numpy(),"frame_index":old.frame_index.to_numpy(),
            "index":np.arange(global_offset,global_offset+len(old)),
            "episode_index":old.episode_index.map(ep_map).to_numpy(dtype=np.int64),
            "task_index":mapped_task,"task_id":mapped_task+1,
            "source_id":np.full(len(old),sid),"source_episode_index":old.episode_index.to_numpy()}
        final_table = numeric_table(cols)
        data_file = sid-1
        data_path = dataset/f"data/chunk-000/file-{data_file:03d}.parquet"
        data_path.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(final_table,data_path)
        tables.append(final_table)
        camera_map = {"observation.images.external_left" if old_number==7 else CAMERAS[0]:CAMERAS[0],CAMERAS[1]:CAMERAS[1]}
        shard_map = {}
        for row in old_episodes:
            for old_camera,camera in camera_map.items():
                chunk,file = (int(row[f"videos/{old_camera}/{x}"]) for x in ("chunk_index","file_index"))
                key=(old_camera,chunk,file)
                if key not in shard_map:
                    file_id=video_counter[camera];video_counter[camera]+=1
                    relative=f"videos/{camera}/chunk-000/file-{file_id:03d}.mp4"
                    shard_map[key]=(file_id,relative)
                    src=base/info["video_path"].format(video_key=old_camera,chunk_index=chunk,file_index=file)
                    video_jobs.append({"source_path":str(src),"destination":str(dataset/relative),
                        "relative_path":relative,"source_id":sid,"original_dataset_number":old_number,
                        "camera":camera,"chunk":0,"file":file_id,
                        "cache_path":str(args.video_cache/old_camera/f"{chunk:03d}-{file:03d}.mp4") if old_number==7 and args.video_cache else None})
            ep=ep_map[row["episode_index"]]
            first,last=int(row["dataset_from_index"]),int(row["dataset_to_index"])
            indices=np.unique(mapped_task[first:last]);assert len(indices)==1
            task_index=int(indices[0]);task=tasks[task_index]
            newrow={"episode_index":ep,"tasks":[task["task"]],"length":last-first,
                "data/chunk_index":0,"data/file_index":data_file,
                "dataset_from_index":global_offset+first,"dataset_to_index":global_offset+last,
                "meta/episodes/chunk_index":0,"meta/episodes/file_index":0,
                "task_id":task_index+1,"source_id":sid,"source_episode_index":int(row["episode_index"])}
            for key,values in cols.items():
                x=values[first:last]
                for stat,value in feature_stats(x if x.ndim>1 else x[:,None]).items():
                    newrow[f"stats/{key}/{stat}"]=value
            for old_camera,camera in camera_map.items():
                chunk,file=(int(row[f"videos/{old_camera}/{x}"]) for x in ("chunk_index","file_index"))
                file_id,_=shard_map[(old_camera,chunk,file)]
                for suffix,value in [("chunk_index",0),("file_index",file_id),
                    ("from_timestamp",row[f"videos/{old_camera}/from_timestamp"]),
                    ("to_timestamp",row[f"videos/{old_camera}/to_timestamp"])]:
                    newrow[f"videos/{camera}/{suffix}"]=value
                for key,value in row.items():
                    if key.startswith(f"stats/{old_camera}/"):
                        newrow[key.replace(old_camera,camera)]=copy.deepcopy(value)
            episodes.append(newrow)
        sources.append({"source_id":sid,"original_dataset_number":old_number,"repo_id":desc["repo_id"],
            "source_sha":desc["sha"],"episodes":len(old_episodes),"frames":len(old),
            "task_ids":[v+1 for v in task_map.values()],"source_weight":1.,
            "camera_mapping":camera_map,"gripper_positive_clipped_count":positive_counts,
            "angle_unit_assumed_degrees":old_number in (1,6,8)})
        provenance.append({"source_id":sid,"repo_id":desc["repo_id"],"source_sha":desc["sha"],
            "original_angle_unit":contract["profile"]["unit"],
            "original_joint_names":contract["source_joint_names"],
            "source_state_position_indices":contract["profile"]["state_indices"],
            "output_joint_names":info["features"]["action"]["names"],
            "gripper_mapping":contract.get("gripper_mapping",{"formula":"min(value,0)","action_scale":1}),
            "arm_action_mapping":contract.get("arm_action_mapping",{"reversed_axes_one_based":[]}),
            "native_to_30hz_mapping":f"provenance/frame_mapping/source-{sid:02d}.parquet"})
        dest=args.output/f"provenance/frame_mapping/source-{sid:02d}.parquet"
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(base/"processing/frame_mapping.parquet",dest)
        global_offset+=len(old)
        print("RELEASE_SOURCE",sid,old_number,len(old),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        videos=list(pool.map(materialize_video,video_jobs))
    # Only videos whose geometry changed need image-statistics recomputation.
    resized={v["relative_path"]:v for v in videos if v["letterboxed"]}
    if resized:
        def image_stats_job(pair):
            key,v=pair;camera=v["camera"]
            relevant=[r for r in episodes if r[f"videos/{camera}/file_index"]==v["file"]]
            return recompute_video_stats(dataset,relevant,{key:v})
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(image_stats_job,resized.items()))
    combined=pa.concat_tables(tables).to_pandas()
    stats={k:feature_stats(np.stack(combined[k]) if k in ("action","observation.state") else combined[k].to_numpy()[:,None]) for k in combined.columns}
    for camera in CAMERAS:stats[camera]=aggregate_image_stats(episodes,camera)
    template=read_json(args.baseline/descriptors[3]["folder"]/"meta/info.json")
    features={k:copy.deepcopy(v) for k,v in template["features"].items() if k in combined.columns or k in CAMERAS}
    for key in ("task_id","source_id","source_episode_index"):
        features[key]={"dtype":"int64","shape":[1],"names":None}
    for camera in CAMERAS:
        features[camera]["shape"]=[480,640,3]
        features[camera]["info"].pop("video.codec",None)
        features[camera]["info"].update({"video.height":480,"video.width":640,"video.fps":30})
        features[camera]["info"]["video.codecs"]=sorted({v["output_probe"]["codec_name"] for v in videos if v["camera"]==camera})
    template.update(features=features,total_frames=len(combined),total_episodes=len(episodes),total_tasks=len(tasks),
        fps=30,robot_type="b601_dm_rs_project_assumed_common_zero",splits={"train":f"0:{len(episodes)}"})
    for key in ("robot_config","total_videos","total_chunks"):template.pop(key,None)
    write_json(dataset/"meta/info.json",template)
    write_json(dataset/"meta/stats.json",stats)
    ep_path=dataset/"meta/episodes/chunk-000/file-000.parquet";ep_path.parent.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist(episodes),ep_path)
    task_frame=pd.DataFrame({"task_index":[t["task_index"] for t in tasks]},index=pd.Index([t["task"] for t in tasks],name="task"))
    task_frame.to_parquet(dataset/"meta/tasks.parquet")
    for task in tasks:
        task["episodes"]=[row["episode_index"] for row in episodes if row["task_id"]==task["task_id"]]
        task["frame_count"]=int((combined.task_id==task["task_id"]).sum())
    rng=np.random.default_rng(42);train=[];val=[]
    for task in tasks:
        ids=rng.permutation(task["episodes"]).tolist()
        count=max(1,min(len(ids)-1,round(len(ids)*.1)))
        val.extend(ids[:count]);train.extend(ids[count:])
    train.sort();val.sort()
    write_json(args.output/"configs/tasks.json",tasks)
    write_json(args.output/"configs/sources.json",sources)
    write_json(args.output/"configs/splits.json",{"seed":42,"method":"episode-stratified by original task; about10%, at leastonevalidation andonetraining per task", "train_episode_indices":train,"val_episode_indices":val})
    write_json(args.output/"configs/sampling.json",{"mode":"source_then_task","source_weights":{str(i):1. for i in range(1,9)},"task_weights":{str(i):1. for i in range(1,28)},"replacement":True,"scope":"training episodes only","frame_policy":"uniform frames within each task"})
    selected=combined[combined.episode_index.isin(train)]
    train_stats={k:feature_stats(np.stack(selected[k])) for k in ("observation.state","action")}
    for camera in CAMERAS:train_stats[camera]=aggregate_image_stats([r for r in episodes if r["episode_index"] in set(train)],camera)
    write_json(args.output/"training/train_stats.json",train_stats)
    write_json(args.output/"provenance/sources.json",provenance)
    write_json(args.output/"checks/video_manifest.json",videos)
    write_json(args.output/"checks/build_summary.json",{"episodes":len(episodes),"frames":len(combined),"tasks":len(tasks),"sources":8,"videos":len(videos),"train_episodes":len(train),"val_episodes":len(val),"all_task_text_original":True,"fps":30,"motor_angle_unit":"radians","source_then_task_equal_weights":True,"official_zero":"user-accepted assumption, not measured","units_168":"degrees operational assumption","known_source6_event":{"original_episode":34,"frames":[106,107],"joint":"gripper state","difference_deg":-197.3682022095,"action_deg":-270,"handling":"retained native30Hz without smoothing or unwrap"}})
    print("BUILD_FINISHED",len(combined),len(episodes),len(videos),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("raw-root","baseline","remaining","output"):p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--video-cache",type=Path)
    build(p.parse_args())
