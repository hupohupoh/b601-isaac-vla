"""Independently reconstruct all release motor values and read every episode."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from process_datasets_30hz import read_json, write_json, read_tables, feature_stats, probe
from b601_vla.dataset30hz import motor_radians, map_gripper, map_arm_actions, ceil_div


def validate(args):
    root=args.release;dsroot=root/"dataset"
    sources=read_json(root/"configs/sources.json");tasks=read_json(root/"configs/tasks.json")
    splits=read_json(root/"configs/splits.json")
    episodes=read_tables((dsroot/"meta/episodes").rglob("*.parquet")).to_pylist()
    data=read_tables((dsroot/"data").rglob("*.parquet")).to_pandas().sort_values("index")
    assert len(data)==749606 and len(episodes)==631 and len(tasks)==27 and len(sources)==8
    assert np.array_equal(data["index"],np.arange(len(data)))
    assert np.array_equal(data.task_id,data.task_index+1)
    assert sorted(set(data.episode_index))==list(range(631))
    train=set(splits["train_episode_indices"]);val=set(splits["val_episode_indices"])
    assert train.isdisjoint(val) and train|val==set(range(631))
    manifest=read_json(args.raw_root/"download_manifest.json")
    descriptors={d["number"]:d for d in manifest}
    results=[]
    for source in sources:
        sid=source["source_id"];old_number=source["original_dataset_number"]
        descriptor=descriptors[old_number];raw=args.raw_root/descriptor["folder"]
        original=read_tables((raw/"data").rglob("*.parquet")).to_pandas().sort_values("index")
        oldeps={row["episode_index"]:row for row in read_tables((raw/"meta/episodes").rglob("*.parquet")).to_pylist()}
        mapping=pq.read_table(root/f"provenance/frame_mapping/source-{sid:02d}.parquet").to_pandas()
        bases=mapping.episode_index.map({k:r["dataset_from_index"] for k,r in oldeps.items()}).to_numpy(dtype=np.int64)
        left=bases+mapping.source_frame_left.to_numpy();right=bases+mapping.source_frame_right.to_numpy()
        alpha=mapping.source_state_alpha.to_numpy()[:,None]
        unit="radians" if old_number==3 else "degrees"
        raw_state=motor_radians(np.stack(original["observation.state"])[:,:7],unit)
        raw_action=motor_radians(np.stack(original.action),unit)
        state=raw_state[left]*(1-alpha)+raw_state[right]*alpha
        action=raw_action[mapping.source_action_index]
        if old_number in (1,6,8):
            for values in (state,action):values[values[:,-1]>0,-1]=0
        else:
            state,action=map_gripper(state,action,action_scale=6 if old_number in (4,9) else 1)
            action=map_arm_actions(action,{4:[3,4,5],9:[1,2,6]}.get(old_number,[]))
        actual=data[data.source_id==sid]
        np.testing.assert_allclose(np.stack(actual["observation.state"]),state,atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(np.stack(actual.action),action,atol=1e-6,rtol=1e-6)
        original_task={int(t["task_index"]):t.get("task",t.get("__index_level_0__")) for t in pq.read_table(raw/"meta/tasks.parquet").to_pylist()}
        rawtask=original.task_index.to_numpy()[mapping.source_action_index]
        mapping_task={t["original_task_index"]:t for t in tasks if t["source_id"]==sid}
        np.testing.assert_array_equal(actual.task_id,[mapping_task[int(i)]["task_id"] for i in rawtask])
        for tid,t in mapping_task.items():
            assert t["task"]==original_task[tid]
            assert any(e in train for e in t["episodes"]) and any(e in val for e in t["episodes"])
        raw_info=read_json(raw/"meta/info.json");fps=raw_info["fps"]
        raw_cameras={1:("wrist_image","overhead_image"),3:("scene","wrist"),4:("side","wrist"),5:("main","wrist"),6:("side","front"),7:("zed_left","wrist_cam"),8:("cam_front","cam_wrist"),9:("side","front")}[old_number]
        for row in (r for r in episodes if r["source_id"]==sid):
            oldrow=oldeps[row["source_episode_index"]]
            for raw_camera,camera in zip(raw_cameras,("external","wrist")):
                original_from=oldrow[f"videos/observation.images.{raw_camera}/from_timestamp"]
                from_frame=round(original_from*fps)
                start=oldrow["dataset_from_index"]
                expected_from=(ceil_div(from_frame*30,fps) if old_number==1 else ceil_div(start*30,fps)-ceil_div((start-from_frame)*30,fps))/30
                np.testing.assert_allclose(row[f"videos/observation.images.{camera}/from_timestamp"],expected_from,atol=1e-8,rtol=0)
                np.testing.assert_allclose(row[f"videos/observation.images.{camera}/to_timestamp"],expected_from+row["length"]/30,atol=1e-8,rtol=0)
        assert np.isfinite(state).all() and np.isfinite(action).all()
        result={"source_id":sid,"original_dataset_number":old_number,"frames":len(actual),"all_numeric_rows_reconstructed":True,"all_original_task_text_retained":True}
        results.append(result);print("NUMERIC_RELEASE",result,flush=True)
    states=np.stack(data["observation.state"]);actions=np.stack(data.action)
    assert np.all(states[:,-1]<=0) and np.all(actions[:,-1]<=0)
    for row in episodes:
        first,last=row["dataset_from_index"],row["dataset_to_index"]
        group=data.iloc[first:last]
        assert len(group)==row["length"] and group.episode_index.nunique()==1
        np.testing.assert_array_equal(group.frame_index,np.arange(len(group)))
        np.testing.assert_allclose(group.timestamp,np.arange(len(group))/30,rtol=0,atol=1e-5)
        assert row["tasks"]==[tasks[int(group.task_index.iloc[0])]["task"]]
        for key,values in [("observation.state",states[first:last]),("action",actions[first:last])]:
            for stat,value in feature_stats(values).items():
                np.testing.assert_allclose(row[f"stats/{key}/{stat}"],value,rtol=1e-6,atol=1e-7)
    train_stats=read_json(root/"training/train_stats.json")
    mask=data.episode_index.isin(train).to_numpy()
    for key,values in [("observation.state",states),("action",actions)]:
        for stat,value in feature_stats(values[mask]).items():
            np.testing.assert_allclose(train_stats[key][stat],value,rtol=1e-6,atol=1e-7)
    videos=read_json(root/"checks/video_manifest.json")
    info=read_json(dsroot/"meta/info.json")
    video_probes={}
    for v in videos:
        actual=probe(dsroot/v["relative_path"])
        assert actual["r_frame_rate"]=="30/1" and (actual["width"],actual["height"])==(640,480)
        assert int(actual["nb_frames"])==v["output_frames"]
        video_probes[v["relative_path"]]=actual
    for camera in ("observation.images.external","observation.images.wrist"):
        assert info["features"][camera]["info"]["video.codecs"]==sorted({v["output_probe"]["codec_name"] for v in videos if v["camera"]==camera})
        assert "video.codec" not in info["features"][camera]["info"]
    for row in episodes:
        for camera in ("observation.images.external","observation.images.wrist"):
            key=f"videos/{camera}/chunk-000/file-{int(row[f'videos/{camera}/file_index']):03d}.mp4"
            start=row[f"videos/{camera}/from_timestamp"];end=row[f"videos/{camera}/to_timestamp"]
            assert round((end-start)*30)==row["length"]
            assert round(end*30)<=int(video_probes[key]["nb_frames"])
    # Pinned upstream manifest integrity, including original small Git-blob files.
    raw_checked=0
    for descriptor in manifest:
        for file in descriptor["files"]:
            path=args.raw_root/descriptor["folder"]/file["path"]
            if file.get("lfs"):
                h=hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda:stream.read(4*1024**2),b""):h.update(chunk)
                assert h.hexdigest()==file["lfs"]["oid"],str(path)
            else:
                payload=path.read_bytes();assert hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest()==file["oid"]
            raw_checked+=1
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["HF_HOME"]=str(args.raw_root/"processing_cache/huggingface")
    os.environ["HF_DATASETS_CACHE"]=str(args.raw_root/"processing_cache/datasets")
    import torch
    torch.set_num_threads(2)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds=LeRobotDataset("local/b601_release_v1",root=dsroot,video_backend="pyav",delta_timestamps={"action":[i/30 for i in range(50)]})
    count=0
    for row in episodes:
        for index in (row["dataset_from_index"],row["dataset_to_index"]-1):
            item=ds[index]
            assert item["task"]==row["tasks"][0]
            assert tuple(item["observation.state"].shape)==(7,)
            expected=np.minimum(np.arange(index,index+50),row["dataset_to_index"]-1)
            np.testing.assert_allclose(item["action"].numpy(),actions[expected],atol=1e-6)
            for camera in ("observation.images.external","observation.images.wrist"):
                assert tuple(item[camera].shape)==(3,480,640)
                assert torch.isfinite(item[camera]).all()
            count+=1
        if count%40==0:print("OFFICIAL_RELEASE_BOUNDARIES",count,flush=True)
    result={"validated":True,"numeric_frames":len(data),"episodes":len(episodes),"tasks":len(tasks),"sources":len(sources),"videos":len(videos),"official_boundary_reads":count,"action_chunk_shape":[50,7],"all_raw_files_match_pinned_manifest":raw_checked,"train_only_numeric_stats_verified":True,"source_results":results}
    write_json(root/"checks/validation.json",result)
    print("FINAL_RELEASE_VALIDATED",result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--release",type=Path,required=True);p.add_argument("--raw-root",type=Path,required=True)
    validate(p.parse_args())
