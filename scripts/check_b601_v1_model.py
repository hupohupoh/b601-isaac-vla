"""Guarded real-data seven-joint forward/backward check, without optimizer updates."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback


def check(project):
    project=project.resolve();release=project/"datasets/b601_dataset_v1"
    output=project/"reports/dataset_v1_model_gradient_check.json"
    visible=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not visible.startswith("GPU-") or "," in visible or any(x.isspace() for x in visible):
        raise ValueError("Only run through gpu_guard with exactly one GPU UUID")
    os.environ.update(HF_HOME=str(project/"cache/huggingface"),HF_DATASETS_CACHE=str(project/"cache/datasets"),
        HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
    report={"status":"not_started","optimizer_updates":0,"physical_task_success":False,
        "gpu_uuid":visible,"checkpoint_written":False,"real_dataset_input":True}
    started=time.monotonic()
    try:
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(2)
        torch.cuda.set_per_process_memory_fraction(.25,device=0)
        sys.path.insert(0,str(release/"training"))
        from release_dataset import load_training_dataset
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.utils.feature_utils import dataset_to_policy_features
        config=SmolVLAConfig.from_pretrained(str(project/"models/SmolVLA-base"),local_files_only=True)
        config.device="cpu";config.load_vlm_weights=False
        config.vlm_model_name=str(project/"models/SmolVLM2-500M-Video-Instruct")
        config.empty_cameras=0;config.compile_model=False
        ds,_=load_training_dataset(release,delta_timestamps={"action":[i/30 for i in range(config.chunk_size)]})
        features=dataset_to_policy_features(ds.meta.features)
        config.input_features={key:features[key] for key in ["observation.state","observation.images.external","observation.images.wrist"]}
        config.output_features={"action":features["action"]}
        assert config.max_state_dim==32 and config.max_action_dim==32
        policy=SmolVLAPolicy.from_pretrained(str(project/"models/SmolVLA-base"),config=config,strict=True,local_files_only=True)
        report["strict_weights_loaded"]=True
        policy.to("cuda:0").train();config.device="cuda:0"
        preprocessor,_=make_pre_post_processors(policy_cfg=config,pretrained_path=None,dataset_stats=ds.meta.stats)
        sample=ds[0]
        keys=["observation.state","action","observation.images.external","observation.images.wrist","task","action_is_pad"]
        batch=torch.utils.data.default_collate([{key:sample[key] for key in keys if key in sample}])
        batch=preprocessor(batch)
        report["input_shapes"]={key:list(value.shape) for key,value in batch.items() if isinstance(value,torch.Tensor)}
        loss,metrics=policy.forward(batch)
        if not torch.isfinite(loss).all():raise ValueError("Nonfinite real-data loss")
        loss.backward()
        parameters=[p for p in policy.parameters() if p.requires_grad and p.grad is not None]
        norm=torch.nn.utils.clip_grad_norm_(parameters,float("inf"),error_if_nonfinite=True)
        if not parameters:raise ValueError("No trainable gradients")
        report.update(status="passed",loss=float(loss.detach().cpu()),finite_gradient_norm=float(norm.detach().cpu()),
            parameters_with_grad=len(parameters),state_dim=7,action_dim=7,image_streams=2,
            max_state_dim=config.max_state_dim,max_action_dim=config.max_action_dim,
            max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
            source_id=int(sample["source_id"]),source_episode_index=int(sample["source_episode_index"]),
            task=sample["task"],elapsed_s=round(time.monotonic()-started,3))
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc())
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report["status"]=="passed" else 2


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--project",type=Path,required=True)
    args=p.parse_args();raise SystemExit(check(args.project))
